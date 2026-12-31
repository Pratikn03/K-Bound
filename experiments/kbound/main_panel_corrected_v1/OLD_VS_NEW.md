# CIFAR-10-C panels: every paper number, printed against corrected

> Working record of the revision, kept unchanged. Table numbers, file names and line numbers are those of an earlier
> version of the paper sources, which are not in this repository. `paper/TABLE_MAP.md` holds the present numbers.

Merged on 28 December 2026 by `merge_groups.py` from the six files `groups/*/OLD_VS_NEW.json`; machine-readable copy: `OLD_VS_NEW.json`. Main panel = 6 corruption types, 2,160 cells per adapter. 15-type grid = 1,350 cells per adapter. Both are retrospective, with one source checkpoint.

- *Printed*: the present source. *Saved records*: the same scripts run again on the saved records. *Corrected*: the same scripts on the recomputed records. No number mixes old and recomputed cells.
- The change of a row whose saved-records value differs from the printed one also contains an effect of the library or the platform.

## 1. Counts

| | Main text | Supplement |
|---|---|---|
| Numbers compared (text, table cells, plotted curves) | 278 | 2,884 |
| of these in tables | 109 | 2,455 |
| changed | 190 | 1,834 |
| unchanged | 88 | 1,050 |
| printed value not reproduced from the saved records | 11 | 106 |
| held: from a diagnosis run, needs a decision (Table S55) | 0 | 39 |
| places where a statement no longer holds as worded | 20 | 68 |
| inventory rows of these places | 17 | 56 |

One entry is one number, one range or one triple, as the group reported it; the groups cut sentences in different ways, so the counts describe the files and not the length of the paper.

The 117 values that are not reproduced: r1_tables 103; core 6; rules 8. `r1_tables` and `rules`: the printed value equals the stored result file (made on Linux), the rerun on this machine differs slightly. `core`: four plotted points of Figure 5 (0.00001) and two values of Section S2.9.

## 2. Headline values: main panel

Current rule, scikit-learn 1.8.0. Regret on the proportion scale. Printed / corrected.

| | Tent | EATA | SAR |
|---|---|---|---|
| Regret of KGA | 0.0018 / 0.0018 | 0.0016 / 0.0017 | 0.0017 / 0.0016 |
| Regret of always adapt | 0.0080 / 0.0079 | 0.0033 / 0.0033 | 0.0003 / 0.0003 |
| Regret of always freeze | 0.1239 / 0.1241 | 0.1313 / 0.1314 | 0.1405 / 0.1405 |
| ADAPT/FREEZE/ABSTAIN | 1,094/334/732; 1,094/328/738 | 1,207/118/835; 1,199/107/854 | 1,430/0/730; 1,432/0/728 |
| Wrong ADAPT | 0 / 0 | 0 / 0 | 1 / 1 |
| Wrong FREEZE | 0 / 1 | 1 / 1 | 0 / 0 |
| Cells without benefit | 721 / 719 | 559 / 556 | 224 / 224 |
| Interval inclusion (nominal 0.90) | 0.9046 / 0.9088 | 0.9060 / 0.9111 | 0.8949 / 0.8986 |
| Share of the attainable gain kept, corrected: KGA / always adapt | 98.5% / 93.6% | 98.7% / 97.5% | 98.8% / 99.8% |

No order between KGA and a fixed policy changes. KGA now makes one wrong FREEZE for Tent.

## 3. Headline values: 15-type grid

scikit-learn 1.9.0; points. The scored type is absent from fitting, except in the rows "random cells". Printed / corrected.

| | Tent | EATA | SAR |
|---|---|---|---|
| Regret of always adapt | 1.135 / 1.023 | 0.291 / 0.283 | 19.350 / 0.018 |
| Regret of always freeze | 8.386 / 8.621 | 10.457 / 10.465 | 0.955 / 12.399 |
| Cells without benefit | 505 / 497 | 260 / 261 | 1206 / 64 |
| KGA, random cells: regret | 0.177 / 0.191 | 0.251 / 0.254 | 0.188 / 0.163 |
| KGA, random cells: ADAPT/FREEZE/ABSTAIN | 691/241/418; 699/204/447 | 850/30/470; 851/15/484 | 86/1,155/109; 1,117/0/233 |
| KGA, random cells: wrong ADAPT | 0 / 1 | 0 / 0 | 4 / 0 |
| KGA, random cells: inclusion (%) | 90.6 / 90.5 | 90.5 / 91.1 | 89.1 / 89.5 |
| KGA, radius from seen types: regret | 0.206 / 0.218 | 0.265 / 0.315 | 0.217 / 0.266 |
| KGA, radius from seen types: ADAPT/FREEZE/ABSTAIN | 676/196/478; 693/184/473 | 852/23/475; 835/25/490 | 72/1,159/119; 1,074/0/276 |
| KGA, radius from seen types: wrong ADAPT | 0 / 0 | 0 / 3 | 1 / 0 |
| KGA, radius from seen types: inclusion (%) | 83.2 / 82.7 | 81.9 / 81.0 | 85.6 / 75.6 |
| KGA, radius from held-out types: regret | 0.249 / 0.279 | 0.499 / 0.512 | 0.269 / 0.850 |
| KGA, radius from held-out types: ADAPT/FREEZE/ABSTAIN | 659/123/568; 665/96/589 | 757/3/590; 749/1/600 | 57/1,146/147; 834/0/516 |
| KGA, radius from held-out types: wrong ADAPT | 0 / 0 | 0 / 0 | 0 / 0 |
| KGA, radius from held-out types: inclusion (%) | 89.9 / 90.0 | 89.9 / 90.0 | 90.7 / 89.3 |
| Point rule, type held out: regret | 0.065 / 0.064 | 0.029 / 0.027 | 0.049 / 0.016 |
| Point rule, type held out: wrong ADAPT | 42 / 52 | 38 / 35 | 11 / 48 |

- With the recomputed records SAR helps in 1,286 of 1,350 cells. Always adapt has lower regret than KGA for SAR with each of the three radii. For EATA it is lower than KGA with both held-out-type designs, and higher than KGA with random cells (0.283 against 0.254). KGA has lower regret than always adapt for Tent.
- With the radius from seen types KGA made 3 wrong ADAPT decisions in 2,602, all for EATA; with the radius from held-out types none.
- The point rule has lower regret than KGA for all three adapters and makes 52, 35 and 48 wrong ADAPT decisions.
- The printed advantage of KGA over both fixed policies for SAR is withdrawn.

## 4. Coverage of the inventory

All 629 rows of `INVENTORY.json` are accounted for: 605 have a result row, 24 have none for the reason given here.

| Inventory row | Reason |
|---|---|
| I419 | design of the controls, no result |
| I420 | the value belongs to group r1_tables, row I309: 1.1 becomes 1.2 points |
| I421 | design of the controls, no result |
| I422 | design of the controls, no result |
| I423 | caption, design only |
| I457 | caption, design only |
| I474 | caption title |
| I477 | definition |
| I486 | design |
| I487 | design |
| I488 | design |
| I511 | caption, weights of the design |
| I512 | caption, primary weight |
| I513 | caption, bootstrap settings |
| I518 | pointer |
| I599 | ImageNet-C only |
| I600 | ImageNet-C only |
| I601 | caption, weights of the design |
| I602 | cell counts of the design |
| I603 | definition |
| I604 | definition |
| I605 | definition |
| I606 | units of the intervals |
| I608 | design |

## 5. The same printed value with different corrected values in two groups

None: no line has one printed value for which two groups give different corrected values.

## 6. Statements that no longer hold as worded

The new wording is in the packets `packets/main_panel.md` and `packets/fifteen.md`.

| Place | Rows | Locating quotation | Why |
|---|---|---|---|
| mainsrc/sec10_conclusion.tex:11 | I013, I164 | `yet had lower regret on every grid panel, so the interval pays only if harm counts several times a missed gain.` | true for the constant radius that the primary results use (4.0 to 6.9 pooled-seed, 5.6 to 12.4 per-seed); not for the scaled radius on Tent (1.5; it was 2.3). The limit of 2 is this file's reading of 'several times' |
| mainsrc/sec1_intro.tex:31 | I013 | `KGA is preferable only when a harmful update is weighted several times more than a missed gain` | true for the constant radius that the primary results use (4.0 to 6.9 pooled-seed, 5.6 to 12.4 per-seed); not for the scaled radius on Tent (1.5; it was 2.3). The limit of 2 is this file's reading of 'several times' |
| mainsrc/sec1_intro.tex:33 | I018 | `On an unseen CIFAR-10-C type inclusion was then 88--92\% (50--100\% by type) and KGA made no false adaptation, but its regret exceeded that of always-` | always-adapt gap for SAR resolved by both intervals (the usage of Section 8.7) |
| mainsrc/sec7_protocols.tex:7 | I039 | `\rev{The SAR records come from a five-seed rerun under one pinned software stack, made after one archived SAR seed could not be reproduced (Supplement` | all three candidates now come from one run on NVIDIA GPUs with PyTorch 2.14.1 (all five stream seeds), so the SAR records are no longer a separate rerun; replace by the short recomputation clause of PASS_C C2.3(b) |
| mainsrc/sec8_results.tex:26 | I057 | `Figure~\ref{fig:mixture} varies the mixture of helpful and harmful cells within a preserved historical Tent seed-0 run.` | the curve is now computed from stream seed 0 of the recomputed records, not from a preserved historical run; write 'within stream seed 0 of the Tent records' |
| mainsrc/sec8_results.tex:55 | I067 | `\caption{Mean oracle regret of always-adapt, always-freeze, and KGA as the harmful fraction $p$ of a constructed CIFAR-10-C Tent stream varies (histor` | 'historical stress-grid run' no longer true; write '(stream seed 0; decisions of a leave-one-cell-out version of the gate)' |
| mainsrc/sec8_results.tex:63 | I071 | `\rev{one false \FREEZE{} for EATA (on a Gaussian-noise cell), one false \ADAPT{} for SAR (on a pixelate cell), and none for Tent.}` | KGA now also makes one false FREEZE for Tent; write: one false FREEZE each for Tent and EATA (both on Gaussian-noise cells) and one false ADAPT for SAR (on a pixelate cell) |
| mainsrc/sec8_results.tex:88 | I090 | `with one false \FREEZE{} where KGA makes none. Across the six CIFAR-10-C and ImageNet-C` | the margin now makes one false ADAPT and two false FREEZE, KGA one false FREEZE |
| mainsrc/sec8_results.tex:90 | I094 | `with false-\ADAPT{} counts that differ by at most one and nearly the same regret` | counts differ by up to 4 (Tent, type held out: KGA 4, top-k 0), and KGA has the higher count |
| mainsrc/sec8_results.tex:92 | I098 | `the percentile-bootstrap interval over six corruption types excludes zero and a $t$ interval does not.` | for EATA the t interval now also excludes zero, barely (lower end 0.001) |
| mainsrc/sec8_results.tex:92 | I099 | `With the constant radius, which the primary results use, the same holds for Tent only` | with the constant radius the bootstrap interval now excludes zero for Tent and for EATA; both t intervals include it |
| mainsrc/sec8_results.tex:92 | I100 | `lower loss than the point rule and both KGA gates for all three CIFAR-10-C candidates` | for Tent at weight 20 the gate (0.105) is above KGA with the scaled radius (0.102); the other 17 comparisons hold |
| mainsrc/sec8_results.tex:92 | I100 | `(none resolved; for SAR at $\lambda = 5$ a tuned margin was lower still)` | against the point rule, EATA at weight 20 is now resolved (both intervals exclude zero, in favour of the gate) |
| mainsrc/sec8_results.tex:92 | I101 | `KGA has the higher loss at every $\lambda$ on CIFAR-10-C Tent and the lower` | for Tent the order reverses at a very large weight (147), because the margin now makes one false ADAPT |
| mainsrc/sec8_results.tex:182 | I113 | `The favorable Tent comparison is a point estimate over six observed corruption types, and it is sensitive to the corruption mix: dropping JPEG alone, ` | without JPEG the advantage over point prediction falls from 0.170 to 0.056 points, about a third; 'nearly removes' must become 'reduces ... by about two thirds'; the reversal against the tuned margin remains (+0.035) |
| mainsrc/sec8_results.tex:184 | I120 | `inclusion ranged from about 20--27\%, depending on the platform, to 96.7\% and was below` | no range by platform is needed: the corrected value is 20.8 with both library versions; the earlier 20 against 27 was a library-version effect, not a platform effect (section 2) |
| mainsrc/sec8_results.tex:184 | I120 | `false \ADAPT{} decisions were at most 0.56\% of cells (SAR on pixelate; 95\% bootstrap` | the maximum is now shared by two pairs |
| mainsrc/sec8_results.tex:184 | I120 | `(SAR on pixelate; 95\% bootstrap interval 0--1.39\%; Supplementary Section~S20.8). Decision errors remained rare, with` | as above; one cell in each of the two pairs |
| mainsrc/sec8_results.tex:186 | I127 | `Its regret rose to 0.58, 0.85 and 1.35 percentage points, above the ATC-style gate for all three candidates (none resolved), below always-adapt for Te` | no ATC-style gap resolved by both intervals; always-adapt gap for SAR resolved by both intervals |
| mainsrc/sec8_results.tex:186 | I128 | `the same design had lower regret than both fixed policies for Tent (resolved) and SAR (not resolved against always-freeze), and higher regret than alw` | SAR below both fixed policies; SAR against always-freeze not resolved |
| supp/suppB.tex:183 | I173 | `makes one false \FREEZE{} ($\FFu = 0.0005$) where KGA makes none. Section~\ref{sec:add-margin} evaluates a` | KGA now makes one false FREEZE itself; 'where KGA makes none' must become 'where KGA makes one' |
| supp/suppB.tex:183 | I173 | `($\FFu = 0.0005$) where KGA makes none. Section~\ref{sec:add-margin} evaluates a genuine $\pm 0.02$ margin` | KGA now makes one false FREEZE itself; 'where KGA makes none' must become 'where KGA makes one' |
| supp/suppB.tex:397 | I199 | `the Tent primary panel: KGA $= 0.0016$, ``AETTA-style'' rule $= 0.0073$, ``POEM-style'' rule $=` | the stored record was made on the earlier records; the corrected values are a rerun of the same script on the recomputed records with the refitted prior-policy gate, so say 'a rerun of that comparison gives' |
| supp/suppB.tex:397 | I199 | `KGA $= 0.0016$, ``AETTA-style'' rule $= 0.0073$, ``POEM-style'' rule $= 0.0088$, always-adapt $= 0.0080$,` | the stored record was made on the earlier records; the corrected values are a rerun of the same script on the recomputed records with the refitted prior-policy gate, so say 'a rerun of that comparison gives'; printed value equals the stored earlier record, not the rerun on the saved panel (0.0074) |
| supp/suppB.tex:397 | I199 | `rule $= 0.0073$, ``POEM-style'' rule $= 0.0088$, always-adapt $= 0.0080$, always-freeze $= 0.1238$. Scoring` | the stored record was made on the earlier records; the corrected values are a rerun of the same script on the recomputed records with the refitted prior-policy gate, so say 'a rerun of that comparison gives' |
| supp/suppB.tex:397 | I199 | ```POEM-style'' rule $= 0.0088$, always-adapt $= 0.0080$, always-freeze $= 0.1238$. Scoring the saved decisions` | the stored record was made on the earlier records; the corrected values are a rerun of the same script on the recomputed records with the refitted prior-policy gate, so say 'a rerun of that comparison gives'; stored record: 0.0079 |
| supp/suppB.tex:397 | I199 | `0.0088$, always-adapt $= 0.0080$, always-freeze $= 0.1238$. Scoring the saved decisions of the two` | the stored record was made on the earlier records; the corrected values are a rerun of the same script on the recomputed records with the refitted prior-policy gate, so say 'a rerun of that comparison gives'; 0.1238 is neither the rerun (0.1239) nor the stored record (0.1241) |
| supp/suppB.tex:397 | I200 | `gives mean regrets of 0.0088 for the ``POEM-style'' rule ($\FAu = 0.2468$), 0.0074 for the ``AETTA-style'' rule` | the saved decisions of the two rules belong to the old records, so for the new records the decisions are recomputed with the same functions (part E2); the words 'Scoring the saved decisions' must change |
| supp/suppB.tex:397 | I200 | `0.0074 for the ``AETTA-style'' rule ($\FAu = 0.2417$), and 0.0018 for KGA` | the saved decisions of the two rules belong to the old records, so for the new records the decisions are recomputed with the same functions (part E2); the words 'Scoring the saved decisions' must change |
| supp/suppC_F.tex:73 | I216 | `statistics on archived $\hat b$) yielded 1,107/359/694 for Tent, 1,241/132/787 for EATA, and 1,446/0/714` | the prediction field of the new records was refitted with the original gate (scikit-learn 1.9.0), not archived; counts recomputed here by the stated rule (pool 431, rank 389) |
| supp/suppC_F.tex:73 | I216 | `$\hat b$) yielded 1,107/359/694 for Tent, 1,241/132/787 for EATA, and 1,446/0/714 for SAR (all` | the prediction field of the new records was refitted with the original gate (scikit-learn 1.9.0), not archived; counts recomputed here by the stated rule (pool 431, rank 389) |
| supp/suppC_F.tex:73 | I216 | `for Tent, 1,241/132/787 for EATA, and 1,446/0/714 for SAR (all with $\FAu = 0.0000$).` | the prediction field of the new records was refitted with the original gate (scikit-learn 1.9.0), not archived; counts recomputed here by the stated rule (pool 431, rank 389) |
| supp/suppC_F.tex:73 | I216 | `for SAR (all with $\FAu = 0.0000$). Harm and false adaptation are defined by` | the prediction field of the new records was refitted with the original gate (scikit-learn 1.9.0), not archived; counts recomputed here by the stated rule (pool 431, rank 389) |
| supp/suppL_S.tex:65 | I263 | `The replay used exact five-seed refitting and five outcome interventions in Python 3.12.13, NumPy 2.4.4 and scikit-learn 1.8.0.` | the replay of the new records ran under Python 3.12.7, not 3.12.13; NumPy and scikit-learn versions unchanged; refit and five interventions were repeated here with the same outcome |
| supp/suppL_S.tex:65 | I265 | `The historical synchronized tables are excluded from current results: their cited archive has 270 cells per seed, and all inspected 432-cell synchroni` | the synchronized arrays belong to the earlier records and do not equal the recomputed ones; write 'equal the primary arrays of the submitted version' |
| supp/suppL_S.tex:127 | I273 | `The provenance audit matches all 106 canonical source/compact hash pairs, all 10 recoverable configuration hashes, and all 6 archived checkpoint hashe` | audit of the saved records. In the new tree the 106 compact hashes match the manifest, but the original files, the configuration hashes and the checkpoint hashes were not audited again; the count also falls when the other panels are removed |
| supp/suppN.tex:4 | I391 | `With a corruption type held out, the counts differ from the stored Linux run by at most eight (SAR).` | compares with a Linux run on the saved records; not available for the recomputed ones |
| supp/suppN.tex:38 | I402 | `That panel differs from the current one only in its SAR records; the Tent and EATA records are identical.` | all 15 record files were replaced, so Tent and EATA records also differ |
| supp/suppN.tex:38 | I404 | `All five SAR seeds were therefore rerun under one pinned stack, and the current panel, like every CIFAR-10-C SAR result in this paper, uses that rerun` | the current panel is now the NVIDIA run, not that rerun |
| supp/suppN.tex:145 | I428 | `counts changed by at most nine cells and mean abstentions rose by 7 to 14 of 2,160 (at most 24 cells in any count in a single seed)` | 16 cells (SAR ADAPT), not at most nine |
| supp/suppN.tex:145 | I428 | `and Tent went from zero to one wrong decision in seven of the ten seeds` | the recorded run now has one wrong decision (a false FREEZE) |
| supp/suppN.tex:145 | I429 | `The zero for Tent belongs to the reported fold assignment (Section~\ref{sec:fur-stability}).` | there is no zero for Tent any more |
| supp/suppN.tex:158 | I432 | `sign was usually still right, and four decisions were wrong. When severity 1 was held out,` | six instead of four: 5 for Tent and 1 for EATA (before: 4 for Tent) |
| supp/suppN.tex:160 | I435 | `Tent, EATA and SAR, so the tabulated 10.5\% for SAR lies above all 30. SAR adapted` | 9.0% (8.98) is inside the new range 3.8--9.1%: 29 of the 30 splits are lower, one is higher. True: 'near the upper end of that range' |
| supp/suppN.tex:160 | I436 | `time, EATA made 169--551 false adaptations at severity 1 in six of the 30, and Tent` | three splits instead of six. On the saved records two more splits had 1 and 14 false adaptations, which the printed sentence leaves out; on the corrected records the other 27 have none |
| supp/suppN.tex:160 | I437 | `With the pinned library versions the CIFAR-10-C action and error counts of Table~\ref{tab:fur-severity} are unchanged, and` | with scikit-learn 1.8.0 Tent adapts on 125 instead of 123 severity-1 cells (pooled 1,130 instead of 1,128); all wrong-decision counts and all EATA and SAR counts are equal. The ImageNet-C half falls away |
| supp/suppN.tex:170 | I445 | `the corruption type held out is 49.5\% here and 50.5\% in the stored Linux run of` | the numbers change, and the reason is the library version, not the operating system: on this Mac scikit-learn 1.8.0 gives the 'stored Linux' value (saved records: 50.5%) and 1.9.0 the value 'here' (49.5%) |
| supp/suppN.tex:182 | I446 | `The corruption-type rows reproduce the stored Linux run of Table~\ref{tab:add-family} exactly for Tent and up to` | now against Table S41 made with scikit-learn 1.8.0: Tent differs by 4 cells (Gaussian noise, 29.4 against 30.6%), EATA by 1 (22.2 against 21.9%); all other Tent and EATA types equal. 'Linux' is not the cause |
| supp/suppN.tex:182 | I447 | `Gaussian noise most, where inclusion is 20.8\% here and 26.7\% there. The boosted trees leave ties` | for SAR only one type differs, and it is JPEG compression: 43.9% here (1.9.0) and 41.4% there (1.8.0), 9 of 360 cells; Gaussian noise is 20.8% in both |
| supp/suppN.tex:196 | I458 | `It used other library versions, and its SAR inclusion (89.5\%) lies just below the ten-seed range.` | HELD: 89.9 lies inside 89.8--90.6 (refits with 1.9.0); it lies just below 90.0--90.7 with 1.8.0 |
| supp/suppN.tex:208 | I461 | `no run had more than two wrong decisions in 2,160, and the order of KGA's regret against the fixed policies never changed` | HELD: up to 4 with 1.9.0, up to 3 with 1.8.0 (Tent, fold assignments) |
| supp/suppN2.tex:63 | I497 | `On the six-type grid D3 gave a pooled inclusion of 88.1\%, 88.1\% and 91.7\% for Tent, EATA and SAR, but 50--100\% by type, with contrast the lowest f` | the largest D3b count is Tent's alone |
| supp/suppN2.tex:63 | I498 | `The cost was regret: 0.58, 0.85 and 1.35 points against 0.18, 0.16 and 0.17 under D1, which is below always-adapt for Tent by 0.22 (interval $-0.74$ t` | SAR t interval excludes zero; ... only just (end within 0.05 of zero) |
| supp/suppN2.tex:63 | I499 | `On the 15-type grid pooled inclusion under D3 was 89.9\%, 89.9\% and 90.7\% (34--100\% by type), with no false adaptation and two false freezes (SAR);` | false freezes only for SAR; SAR below both fixed policies; SAR: t excludes zero against always-adapt, not against always-freeze |
| supp/suppN2.tex:63 | I500 | `KGA under D3 had higher regret than the ATC-style gate for all three candidates (the bootstrap interval includes zero for Tent only, the $t$ interval ` | ATC: bootstrap includes zero for Tent only; ATC: t includes zero for all three |
| supp/suppN2.tex:63 | I502 | `For SAR it had lower regret than all four gates, but only the bootstrap interval against the drift gate, which never adapts, excludes zero, and its $t` | SAR below all four gates; only the drift-gate bootstrap excludes zero; drift gate never adapts for SAR |
| supp/suppN2.tex:63 | I504 | `A tuned threshold on the drop in prediction balance had lower regret than KGA under D3 on five of the six panels, all but 15-type SAR, with bootstrap ` | lower on every panel but 15-type SAR; bootstrap excludes zero on the panels where it is lower; t includes zero for six-type Tent and EATA only (among those) |
| supp/suppN2.tex:63 | I505 | `had lower regret than KGA, both fixed policies and each external gate on all six panels, with bootstrap intervals excluding zero (only marginally agai` | all bootstrap intervals exclude zero; borderline against the entropy gate on 15-type SAR (lower end within 0.02 of zero) |
| supp/suppN2.tex:63 | I507 | `Elsewhere they include zero against KGA for six-type Tent and EATA and 15-type SAR, against the ATC-style gate for six-type Tent, and for SAR against ` | exactly this set of t intervals includes zero |
| supp/suppN2.tex:65 | I508 | `its SAR configuration is not the reference one (layer 4 not frozen, learning rate 0.004) and 89\% of its SAR cells do not benefit from adaptation, so ` | the SAR configuration and its harm: most SAR cells do not benefit; always-adapt far above KGA for SAR |
| supp/suppN2.tex:85 | I514 | `with the constant radius only the Tent interval excludes zero.` | the EATA bootstrap interval now excludes zero too |
| supp/suppN2.tex:85 | I515 | `The $t$ intervals over the six types include zero for all of these weight-20 differences` | false for EATA with the scaled radius (lower end 0.001) |
| supp/suppN2.tex:101 | I523 | `Both intervals exclude zero for KGA against always-freeze for all three candidates on the six-type grid, with random cells and with the radius from he` | 15 types: Tent and EATA (and not SAR) |
| supp/suppN2.tex:101 | I524 | `They also do so for Tent against always-adapt and the confidence and entropy gates with random cells, and for Tent against always-adapt and the ATC-st` | SAR against always-adapt, 15 types, in favour of KGA |
| supp/suppN2.tex:101 | I526 | `Against KGA, both exclude zero for SAR relative to always-adapt on the six-type grid with the radius from held-out types, where the $t$ interval only ` | SAR, always-adapt, six types; no other Table S65 contrast against KGA excluded by both |
| supp/suppN2.tex:101 | I527 | `Only the bootstrap interval excludes zero for Tent against the ATC-style gate and for SAR against every gate with random cells, for SAR against always` | SAR, always-freeze, 15 types; harm weight 20, all three |
| supp/suppN2.tex:101 | I527 | `the same holds for several contrasts against KGA, namely SAR relative to always-adapt and all three candidates relative to the point rule with random ` | ATC-style, D3, EATA and SAR |
| supp/suppN2.tex:113 | I546 | `It includes zero for Tent and EATA on the six-type grid and for SAR on the 15-type grid, and for SAR on the six-type grid the answer depends on the so` | includes zero: six-type Tent and EATA, 15-type SAR (both versions); six-type SAR differs between versions |
| supp/suppN2.tex:113 | I547 | `Always-adapt also had lower regret than KGA with the held-out-type radius for EATA (0.328 against 0.854 points) and SAR (0.034 against 1.345) on the s` | always-adapt lower for exactly these three panels; below the usual radius for exactly six-type SAR |
| supp/suppN2.tex:115 | I550 | `The point prediction had the wrong sign on 7.9\%, 6.7\% and 9.6\% of cells for Tent, EATA and SAR on the six-type grid and on 6.7\%, 4.7\% and 2.3\% o` | all wrong-sign shares below 10% |
| supp/suppN2.tex:117 | I556 | `its SAR configuration is not the reference one, and 89\% of its SAR cells do not benefit from adaptation.` | a large share of SAR cells without benefit, given as a limitation |
| supp/suppN2.tex:121 | I565 | `The point rule has the lower regret on all six panels, but against KGA with the held-out-type radius the $t$ interval of that difference excludes zero` | exactly 15-type Tent and EATA in both versions |
| supp/suppN2.tex:121 | I566 | `Always adapt also has lower regret than KGA with the held-out-type radius for EATA on both grids and for SAR on the six-type grid.` | exactly these three panels |
| supp/suppN2.tex |  | `JPEG is JPEG compression; $^{\dagger}$elastic transform, snow and zoom blur.` | the dagger is used in the table (three tied worst types for always-adapt, 15-type SAR) |
| supp/suppR.tex:4 | I299 | `The replays and simulations of this section were run on Linux/x86-64 with the pinned library versions (NumPy 2.4.4, SciPy 1.17.1 and scikit-learn 1.8.` | the records now come from NVIDIA GPUs and the gate was fitted on macOS/arm64; the CIFAR-10-C replays of this section are rerun on macOS/arm64, not on Linux |
| supp/suppR.tex:4 | I300 | `With identical inputs, predictions differ slightly between the two platforms, which changes action counts on the primary panels by at most three cells` | measured on the saved records only; no Linux run on the recomputed records exists (between library versions on macOS the counts change by at most three) |
| supp/suppR.tex:25 | I323, I324 | `makes one false \FREEZE{} ($\FFu = 0.0005$) where KGA makes none. That cell has` | two false FREEZE, and KGA now makes one |
| supp/suppR.tex:25 | I325 | `That cell has predicted benefit $-0.0247$, measured benefit $+0.0040$ and KGA radius 0.0267. Regret` | there are two cells; on the first KGA makes the same error, on the second it abstains |
| supp/suppR.tex:27 | I327 | `no false \ADAPT, one false \FREEZE{} and regret 0.154 percentage points, slightly lower than` | one false ADAPT and two false FREEZE |
| supp/suppR.tex:141 | I340 | `The lowest value, SAR on Gaussian noise, is not numerically stable: the same code` | see section 2: '20.8% on macOS' named the wrong cause, and the corrected record gives 20.8 with both library versions |
| supp/suppR.tex:165 | I361 | `false-\ADAPT{} counts and regret are almost identical. This is expected: within a fold the` | regret is almost identical, false-ADAPT counts are not: 4 against 0 (Tent) and 2 against 0 (EATA) with the type held out, 1 against 0 for SAR on random cells |
| supp/suppR.tex:169 | I370 | `KGA has higher loss at every $\lambda$ on CIFAR-10-C Tent, lower loss at every` | the order for Tent reverses at 147 |
| supp/suppR.tex:169 | I371 | `the corresponding values are 26 for Tent and 2.8 for EATA, and KGA has` | Tent 56 instead of 26; for EATA KGA now has the higher loss at every weight (unfavourable to KGA) |
| supp/suppR.tex:246 | I384 | `has far lower regret, with one to three wrong decisions. The KGA rows of` | wrong decisions of KGA are now 6 (Tent), 3 (EATA) and 0 (SAR) |
| supp/suppT.tex:219 | I594 | `a lower weighted loss than the point rule and than KGA with either radius for all three candidates at weights 5 and 20.` | false for Tent at weight 20 against KGA with the scaled radius (0.105 against 0.102) |
| supp/suppT.tex:219 | I597 | `at weight 20 the gain over KGA with the same radius was only 0.003 to 0.032 points.` | there is no gain for Tent (-0.003); EATA +0.010, SAR +0.006 |
| supp/suppT.tex:219 | I597, I607 | `None of these differences excludes zero under both kinds of interval` | one exception: point rule at weight 20 for EATA |
| supp/suppT.tex:223 | I607 | `no difference between the gate, with either radius, and the point rule, either KGA gate or the tuned margin excludes zero under both kinds` | one exception: point rule minus gate with the scaled radius at weight 20 for EATA |

## 7. All rows, by paper file and place

Bold: changed. `*`: the saved records do not give the printed value. S: statement or design constant without a number.


### mainsrc/backmatter.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 17 | I629 |  | statement | `the saved per-cell evaluation records of most benchmarks` | S |  |  | yes |

### mainsrc/main.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 69 | I001 |  | statement | `On CIFAR-10-C (retrospective; one checkpoint; calibrated on the scored corruption types) its regret was below ` | S |  |  | yes |
| 69 | I002 |  | false ADAPT, KGA | `In the reported folds it made 0, 0 and 1 false adaptations per 2,160 cells` | 0, 0 and 1 | 0, 0 and 1 | 0, 0 and 1 | yes |
| 69 | I002 |  | false ADAPT, point rule | `its point predictor made 88, 70 and 142 at lower regret.` | 88, 70 and 142 | 88, 70 and 142 | **90, 67 and 137** | yes |
| 69 | I002 |  | point rule below KGA in regret | `its point predictor made 88, 70 and 142 at lower regret.` | S |  | true: 0.038 < 0.181, 0.027 < 0.171, 0.030 < 0.164 | yes |
| 69 | I003 |  | number | `lower regret. Pooled inclusion of 90\% intervals was 86--91\% within that grid's nuisance factors, 50.5--60.7\` | was 86--91\% | was 86--91\% | **was 87--91\%** | yes |
| 69 | I003 |  | number | `86--91\% within that grid's nuisance factors, 50.5--60.7\% on unseen corruption types, and below nominal for u` | 50.5--60.7\% on unseen corruption types | 50.5--60.7\% on unseen corruption types | **48.8--61.5\% on unseen corruption types** | yes |
| 69 | I003 |  | statement or constant of the design | `Pooled inclusion of 90\% intervals was 86--91\% within that grid's nuisance factors, 50.5--60.7\% on unseen co` | S |  |  | yes |
| 69 | I004 |  | number 1 of 1 in the sentence | `A radius from held-out corruption types restored 88--92\% pooled inclusion without false adaptations, but regr` | 88--92 | 88--92 | 88--92 | yes |
| 69 | I009 |  | KGA below the four gates | `its regret was below four simple gates and below both fixed policies for Tent (resolved)` | S |  | true: Tent 0.181 against 0.791/0.806/12.409/0.385; EATA 0.171 against 0.268/0.301/13.138/0.207; SAR 0.164 against 0.382/0.571/10.559/0.869 | yes |

### mainsrc/sec10_conclusion.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 9 | I161 |  | wrong decisions | `An accuracy-scale version of the rule was never wrong on CIFAR-10-C, but decided only` | none | [0, 0, 0] | [0, 0, 0] | yes |
| 9 | I161 |  | cells committed (%) | `but decided only 22--25\% of cells, with far higher regret than always-adapt; on ImageNet-C,` | 22--25 | 22--25 | 22--25 | yes |
| 9 | I161 |  | regret of the rule against always-adapt | `with far higher regret than always-adapt; on ImageNet-C, with an uninformative margin, 14 of` | far higher | 6.11, 5.84, 7.47 \| 0.80, 0.33, 0.03 | **6.14, 5.88, 7.47 \| 0.79, 0.33, 0.03** | yes |
| 11 | I013, I164 |  | break-even weights above 2 | `yet had lower regret on every grid panel, so the interval pays only if harm counts several times a missed gain` | S |  | FALSE: break-even weights 1.5--6.9 (pooled-seed), 5.6--12.4 (per-seed) | partly |
| 11 | I162 |  | statement | `\rev{On CIFAR-10-C (retrospective, one source checkpoint, fitted on cells that include the scored corruption t` | S |  |  | yes |
| 11 | I163 |  | false adaptations | `always-adapt for SAR. It made 0, 0 and 1 false adaptations per 2,160 cells` | 0, 0 and 1 | 0, 0 and 1 | 0, 0 and 1 | yes |
| 11 | I164 |  | false ADAPT, point rule | `Its point predictor made 88, 70 and 142, yet had lower regret on every grid panel` | 88, 70 and 142 | 88, 70 and 142 | **90, 67 and 137** | yes |
| 11 | I164 |  | point rule below KGA in regret | `Its point predictor made 88, 70 and 142, yet had lower regret on every grid panel` | S |  | true: 0.038 < 0.181, 0.027 < 0.171, 0.030 < 0.164 | yes |
| 11 | I164 |  | false ADAPT, KGA | `It made 0, 0 and 1 false adaptations per 2,160 cells in the reported folds.` | 0, 0 and 1 | 0, 0 and 1 | 0, 0 and 1 | yes |
| 11 | I165 |  | statement or constant of the design | `On CIFAR-10-C, pooled inclusion was near nominal within the grid's nuisance factors, although not for every` | S |  |  | yes |
| 11 | I166 |  | number 1 of 1 in the sentence | `A radius from types outside the fit restored pooled inclusion to 88--92\% without false adaptations, with regr` | 88--92 | 88--92 | 88--92 | yes |

### mainsrc/sec1_intro.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 21 | I005 |  | statement or design | `\item \rev{\textbf{An empirical account of the accuracy-scale rule and of where KGA's calibration holds.}` | S |  |  | yes |
| 21 | I006 |  | wrong decisions of the accuracy-scale rule | `The accuracy-scale rule made no wrong decision on CIFAR-10-C, but it committed on only` | none | [0, 0, 0] | [0, 0, 0] | yes |
| 21 | I006 |  | cells committed (%) | `it committed on only 22--25\% of cells and its regret was far above that` | 22--25 | 22--25 | 22--25 | yes |
| 21 | I006 |  | regret of the rule against always-adapt (points; Tent, EATA, SAR) | `its regret was far above that of always-adapt; on ImageNet-C its margin was uninformative` | far above | 6.11, 5.84, 7.47 \| 0.80, 0.33, 0.03 | **6.14, 5.88, 7.47 \| 0.79, 0.33, 0.03** | yes |
| 21 | I007 |  | statement or design | `Section~\ref{sec:transfer-map} maps where KGA's interval kept its nominal coverage.}` | S |  |  | yes |
| 30 | I008 |  | KGA, Tent, pp | `than both fixed policies for Tent (0.18 percentage points against 0.80 for always-adapt and` | 0.18 | 0.18 | 0.18 | yes |
| 30 | I008 |  | always-adapt, Tent, pp | `for Tent (0.18 percentage points against 0.80 for always-adapt and 12.39 for always-freeze; both` | 0.80 | 0.80 | **0.79** | yes |
| 30 | I008 |  | always-freeze, Tent, pp | `points against 0.80 for always-adapt and 12.39 for always-freeze; both intervals exclude zero) and` | 12.39 | 12.39 | **12.41** | yes |
| 30 | I009 |  | KGA below the four gates | `For all three it also had lower regret than four simple gates that we implemented` | S |  | true: Tent 0.181 against 0.791/0.806/12.409/0.385; EATA 0.171 against 0.268/0.301/13.138/0.207; SAR 0.164 against 0.382/0.571/10.559/0.869 | yes |
| 30 | I009 |  | closest gate: not both intervals exclude zero | `no gap to the closest gate is resolved, and with the radius of finding~(iv) its regret exceeds that of the gat` | S |  | true: Tent (atc) +0.205, bootstrap [+0.055, +0.396], t [-0.044, +0.453]; EATA (atc) +0.036, bootstrap [-0.073, +0.109], t [-0.102, +0.175]; SAR (conf) +0.218, b | yes |
| 30 | I009 |  | KGA with radius from held-out types above ATC-style gate | `no gap to the closest gate is resolved, and with the radius of finding~(iv) its regret exceeds that of the gat` | S |  | true: Tent 0.667 against 0.385, EATA 0.793 against 0.207, SAR 1.219 against 0.869 | yes |
| 31 | I010 |  | point rule: lower regret, more false ADAPT | `The interval is a conservative threshold, not a better ranking.` | S |  | true: 0.038 < 0.181, 0.027 < 0.171, 0.030 < 0.164; false ADAPT 90, 67 and 137 against 0, 0 and 1 | yes |
| 31 | I011 |  | false ADAPT, KGA | `In the reported folds KGA made 0, 0 and 1 false adaptations for Tent, EATA and SAR in 2,160 CIFAR-10-C cells e` | 0, 0 and 1 | 0, 0 and 1 | 0, 0 and 1 | yes |
| 31 | I012 |  | false ADAPT, point rule | `A point rule on the same predictions made 88, 70 and 142, but had lower regret on every CIFAR-10-C` | 88, 70 and 142 | 88, 70 and 142 | **90, 67 and 137** | yes |
| 31 | I012 |  | point rule below KGA in regret | `A point rule on the same predictions made 88, 70 and 142, but had lower regret on every CIFAR-10-C` | S |  | true: 0.038 < 0.181, 0.027 < 0.171, 0.030 < 0.164 | yes |
| 31 | I013 |  | break-even weights above 2 | `KGA is preferable only when a harmful update is weighted several times more than a missed gain` | S |  | FALSE: break-even weights 1.5--6.9 (pooled-seed), 5.6--12.4 (per-seed) | partly |
| 32 | I014 |  | statement or constant of the design | `\item \rev{\textbf{Calibration was lost under most unseen shift types.}` | S |  |  | yes |
| 32 | I015 |  | number | `CIFAR-10-C, pooled inclusion of nominal 90\% intervals was 86.1--91.4\% within the grid's nuisance factors (on` | was 86.1--91.4\% | was 86.1--91.4\% | **was 86.9--91.2\%** | yes |
| 32 | I015 |  | number | `it was not reliable even there) but 50.5--60.7\% on unseen corruption types. Calibration also failed for` | 50.5--60.7\% on unseen | 50.5--60.7\% on unseen | **48.8--61.5\% on unseen** | yes |
| 32 | I016 |  | statement or constant of the design | `Calibration also failed for unseen severities, adaptation strengths (Tent and EATA), domains and hospital grou` | S |  |  | yes |
| 33 | I017 |  | statement | `\textbf{A radius from corruption types held out of the fit restored pooled inclusion, at a cost in regret.}` | S |  |  | yes |
| 33 | I018 |  | number 1 of 2 in the sentence | `On an unseen CIFAR-10-C type inclusion was then 88--92\% (50--100\% by type) and KGA made no false adaptation,` | 88--92 | 88--92 | 88--92 | no |
| 33 | I018 |  | number 2 of 2 in the sentence | `On an unseen CIFAR-10-C type inclusion was then 88--92\% (50--100\% by type) and KGA made no false adaptation,` | 50--100 | 50--100 | 50--100 | no |
| 33 | I019 |  | statement | `A second, exploratory grid is reported in Supplementary Section~S23.11.` | S |  |  | yes |

### mainsrc/sec4_frontier.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 162 | I020 |  | statement or design | `\rev{On CIFAR-10-C, where benefits are larger, we ran an accuracy-scale version of the rule` | S |  |  | yes |
| 162 | I021 |  | declared budgets | `The budget was the largest of the five other types' held-out 90th percentiles of` | 0.18--0.34 | 0.18--0.34 | 0.18--0.34 | yes |
| 164 | I022 |  | cells committed (%) | `\rev{The rule committed on only 22--25\% of cells, with 485, 542 and 475 \ADAPT{}` | 22--25 | 22--25 | 22--25 | yes |
| 164 | I022 |  | ADAPT decisions (Tent, EATA, SAR) | `with 485, 542 and 475 \ADAPT{} decisions for Tent, EATA and SAR and no` | 485, 542, 475 | 485, 542, 475 | **483, 539, 475** | yes |
| 164 | I022 |  | FREEZE decisions | `for Tent, EATA and SAR and no \FREEZE{} decision. All were at severity~5 and` | [0, 0, 0] | [0, 0, 0] | [0, 0, 0] | yes |
| 164 | I023 |  | severity of the ADAPT cells | `All were at severity~5 and in the correct direction. Its regret was 5.8--7.5 percentage` | all severity 5 | {'s1': 0, 's5': 485}; {'s1': 0, 's5': 542}; {'s1': 0, 's5': 475} | **{'s1': 0, 's5': 483}; {'s1': 0, 's5': 539}; {'s1': 0, 's5': 475}** | yes |
| 164 | I024 |  | regret of the rule (points) | `Its regret was 5.8--7.5 percentage points, against 0.16--0.20 for KGA and 0.03--0.80 for always-adapt.` | 5.8--7.5 | 5.8--7.5 | **5.9--7.5** | yes |
| 164 | I024 |  | KGA regret, type held out (points) | `against 0.16--0.20 for KGA and 0.03--0.80 for always-adapt. The budget covered the realized residual` | 0.16--0.20 | 0.16--0.19* | 0.16--0.20 | yes |
| 164 | I024 |  | always-adapt regret (points) | `for KGA and 0.03--0.80 for always-adapt. The budget covered the realized residual on 93--97\%` | 0.03--0.80 | 0.03--0.80 | **0.03--0.79** | yes |
| 164 | I025 |  | cells with the residual inside the budget (%) | `The budget covered the realized residual on 93--97\% of all cells. On 77, 148` | 93--97 | 93--97 | 93--97 | yes |
| 164 | I026 |  | committed cells outside the budget | `On 77, 148 and 34 of the committed cells it did not, and on` | 77, 148, 34 | 77, 148, 34 | **78, 153, 34** | yes |
| 164 | I026 |  | of these, residual in favour of ADAPT | `on 216 of those 259 the residual was in the direction that favors \ADAPT{},` | 216 of 259 | 216 of 259 | **215 of 265** | yes |
| 173 | I027 |  | Figure 3 left, Tent | `\addplot[color=red!70!orange, mark=*, mark size=1.5pt, thick] coordinates {(0.00,14.86) (0.02,9.49) (0.05,4.31` | (0.00,14.86) (0.02,9.49) (0.05,4.31) (0.10,0.28) (0.20,0.00) | (0.00,14.86) (0.02,9.49) (0.05,4.31) (0.10,0.28) (0.20,0.00) | **(0.00,15.00) (0.02,9.44) (0.05,4.17) (0.10,0.23) (0.20,0.00)** | yes |
| 175 | I028 |  | Figure 3 left, EATA | `\addplot[color=blue!60!black, mark=square*, mark size=1.5pt, thick] coordinates {(0.00,13.89) (0.02,4.26) (0.0` | (0.00,13.89) (0.02,4.26) (0.05,0.32) (0.10,0.00) (0.20,0.00) | (0.00,13.89) (0.02,4.26) (0.05,0.32) (0.10,0.00) (0.20,0.00) | **(0.00,14.54) (0.02,4.07) (0.05,0.37) (0.10,0.00) (0.20,0.00)** | yes |
| 177 | I029 |  | Figure 3 left, SAR | `\addplot[color=teal!80!black, mark=triangle*, mark size=1.5pt, thick] coordinates {(0.00,31.71) (0.02,9.44) (0` | (0.00,31.71) (0.02,9.44) (0.05,0.00) (0.10,0.00) (0.20,0.00) | (0.00,31.71) (0.02,9.44) (0.05,0.00) (0.10,0.00) (0.20,0.00) | (0.00,31.71) (0.02,9.44) (0.05,0.00) (0.10,0.00) (0.20,0.00) | yes |
| 181 | I030 |  | Figure 3 right, Tent | `\addplot[color=red!70!orange, mark=*, mark size=1.5pt, thick] coordinates {(0.00,71.20) (0.02,61.94) (0.05,51.` | (0.00,71.20) (0.02,61.94) (0.05,51.81) (0.10,41.53) (0.20,32.87) | (0.00,71.20) (0.02,61.94) (0.05,51.81) (0.10,41.53) (0.20,32.87) | **(0.00,71.71) (0.02,61.25) (0.05,51.62) (0.10,41.48) (0.20,32.82)** | yes |
| 182 | I031 |  | Figure 3 right, EATA | `\addplot[color=blue!60!black, mark=square*, mark size=1.5pt, thick] coordinates {(0.00,84.07) (0.02,58.70) (0.` | (0.00,84.07) (0.02,58.70) (0.05,45.97) (0.10,40.60) (0.20,30.93) | (0.00,84.07) (0.02,58.70) (0.05,45.97) (0.10,40.60) (0.20,30.93) | **(0.00,84.40) (0.02,58.10) (0.05,46.20) (0.10,40.56) (0.20,30.97)** | yes |
| 183 | I032 |  | Figure 3 right, SAR | `\addplot[color=teal!80!black, mark=triangle*, mark size=1.5pt, thick] coordinates {(0.00,93.19) (0.02,51.06) (` | (0.00,93.19) (0.02,51.06) (0.05,40.42) (0.10,35.74) (0.20,28.10) | (0.00,93.19) (0.02,51.06) (0.05,40.42) (0.10,35.74) (0.20,28.10) | **(0.00,93.19) (0.02,51.06) (0.05,40.42) (0.10,35.74) (0.20,28.15)** | yes |
| 185 | I033 |  | statement or design | `\caption{\rev{An accuracy-scale version of the frontier rule on 2,160 CIFAR-10-C cells per adapter, each` | S |  |  | yes |
| 185 | I034 |  | statement or design | `Right: cells receiving any \ADAPT{} or \FREEZE{} decision. Budgets declared from the other corruption` | S |  |  | yes |
| 185 | I035 |  | declared budgets | `Budgets declared from the other corruption types were 0.18--0.34; under them the rule abstained` | 0.18--0.34 | 0.18--0.34 | 0.18--0.34 | yes |
| 185 | I035 |  | cells abstained (%) | `the rule abstained on 75--78\% of cells and made no wrong decision on the` | 75--78 | 75--78 | 75--78 | yes |
| 185 | I035 |  | wrong decisions | `and made no wrong decision on the rest. Retrospective; details are in Supplementary Section~S20.12,` | none | [0, 0, 0] | [0, 0, 0] | yes |
| 185 | I036 |  | statement or design | `Retrospective; details are in Supplementary Section~S20.12, and \ADAPT, \FREEZE{} and \ABSTAIN{} counts for ev` | S |  |  | yes |

### mainsrc/sec6_kga.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 9 | I037 |  | share of cells with opposite actions | `also never opposed each other, and that version committed on 34--41\% as many cells.` | never | [0.0, 0.0, 0.0] | [0.0, 0.0, 0.0] | yes |
| 9 | I037 |  | commitments relative to KGA (%) | `that version committed on 34--41\% as many cells. When the residual grew at deployment,` | 34--41 | 34--41 | 34--41 | yes |
| 123 | I038 |  | statement | `at most 9. All candidates were produced with the PyTorch \cite{r32} implementations of the` | S |  |  | yes |

### mainsrc/sec7_protocols.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 7 | I039 |  | statement | `\rev{The SAR records come from a five-seed rerun under one pinned software stack, made after one archived SAR ` | S |  |  | no |
| 7 | I040 |  | statement | `meant three-way cell-outcome-disjoint cross-fitting in which every scored fold received its own estimator-fit ` | S |  |  | yes |
| 55 | I041 |  | Holm floor, Tent contrasts | `can never fall below $6/64 = 0.09375$, and the Tent contrasts land exactly on` | 0.09375 | 0.09375 | 0.09375 | yes |

### mainsrc/sec8_results.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 5 | I042 |  | statement | `All three CIFAR-10-C candidates go through the same current rule in Table~\ref{tab:primary}, and they do not b` | S |  |  | yes |
| 5 | I043 |  | statement | `With Tent and with EATA, KGA's measured point regret comes in under both always-adapt and always-freeze.` | S |  |  | yes |
| 5 | I044 |  | statement | `With SAR it does not; there, always-adapt beats KGA.` | S |  |  | yes |
| 7 | I045 |  | statement | `\rev{KGA made no false adaptation for Tent and EATA and one for SAR.` | S |  |  | yes |
| 7 | I046 |  | number 1 of 9 in the sentence | `over 100 alternatives KGA made 0 to 3 false adaptations for Tent (none in 71\% of them), 0 to 1 for EATA (none` | 0 | 0 | 0 | yes |
| 7 | I046 |  | number 2 of 9 in the sentence | `over 100 alternatives KGA made 0 to 3 false adaptations for Tent (none in 71\% of them), 0 to 1 for EATA (none` | 3 | 3 | 3 | yes |
| 7 | I046 |  | number 3 of 9 in the sentence | `over 100 alternatives KGA made 0 to 3 false adaptations for Tent (none in 71\% of them), 0 to 1 for EATA (none` | 71 | 71 | 71 | yes |
| 7 | I046 |  | number 4 of 9 in the sentence | `over 100 alternatives KGA made 0 to 3 false adaptations for Tent (none in 71\% of them), 0 to 1 for EATA (none` | 0 | 0 | 0 | yes |
| 7 | I046 |  | number 5 of 9 in the sentence | `over 100 alternatives KGA made 0 to 3 false adaptations for Tent (none in 71\% of them), 0 to 1 for EATA (none` | 1 | 1 | **2** | yes |
| 7 | I046 |  | number 6 of 9 in the sentence | `over 100 alternatives KGA made 0 to 3 false adaptations for Tent (none in 71\% of them), 0 to 1 for EATA (none` | 92 | 92 | **66** | yes |
| 7 | I046 |  | number 7 of 9 in the sentence | `over 100 alternatives KGA made 0 to 3 false adaptations for Tent (none in 71\% of them), 0 to 1 for EATA (none` | 0 | 0 | 0 | yes |
| 7 | I046 |  | number 8 of 9 in the sentence | `over 100 alternatives KGA made 0 to 3 false adaptations for Tent (none in 71\% of them), 0 to 1 for EATA (none` | 1 | 1 | **2** | yes |
| 7 | I046 |  | number 9 of 9 in the sentence | `over 100 alternatives KGA made 0 to 3 false adaptations for Tent (none in 71\% of them), 0 to 1 for EATA (none` | 85 | 85 | **88** | yes |
| 7 | I047 |  | number 1 of 1 in the sentence | `zero in six types (Tent and EATA) is still compatible, at one-sided 95\% confidence, with up to 39.3\% of type` | 39.3 | 39.3 | 39.3 | yes |
| 17 | I048 |  | KGA regret | `Tent & 2160 & 0.0018 & 0.0080 & 0.1239 & 1094/334/732 & 0.0000 &` | 0.0018 | 0.0018 | 0.0018 | yes |
| 17 | I048 |  | always-adapt regret | `Tent & 2160 & 0.0018 & 0.0080 & 0.1239 & 1094/334/732 & 0.0000 &` | 0.0080 | 0.0080 | **0.0079** | yes |
| 17 | I048 |  | always-freeze regret | `2160 & 0.0018 & 0.0080 & 0.1239 & 1094/334/732 & 0.0000 & 0.6611 \\` | 0.1239 | 0.1239 | **0.1241** | yes |
| 17 | I048 |  | A/F/U | `2160 & 0.0018 & 0.0080 & 0.1239 & 1094/334/732 & 0.0000 & 0.6611 \\` | 1094/334/732 | 1094/334/732 | **1094/328/738** | yes |
| 17 | I048 |  | FA_u | `2160 & 0.0018 & 0.0080 & 0.1239 & 1094/334/732 & 0.0000 & 0.6611 \\` | 0.0000 | 0.0000 | 0.0000 | yes |
| 17 | I048 |  | commitment | `2160 & 0.0018 & 0.0080 & 0.1239 & 1094/334/732 & 0.0000 & 0.6611 \\` | 0.6611 | 0.6611 | **0.6583** | yes |
| 18 | I049 |  | KGA regret | `EATA & 2160 & 0.0016 & 0.0033 & 0.1313 & 1207/118/835 & 0.0000 &` | 0.0016 | 0.0016 | **0.0017** | yes |
| 18 | I049 |  | always-adapt regret | `EATA & 2160 & 0.0016 & 0.0033 & 0.1313 & 1207/118/835 & 0.0000 &` | 0.0033 | 0.0033 | 0.0033 | yes |
| 18 | I049 |  | always-freeze regret | `2160 & 0.0016 & 0.0033 & 0.1313 & 1207/118/835 & 0.0000 & 0.6134 \\` | 0.1313 | 0.1313 | **0.1314** | yes |
| 18 | I049 |  | A/F/U | `2160 & 0.0016 & 0.0033 & 0.1313 & 1207/118/835 & 0.0000 & 0.6134 \\` | 1207/118/835 | 1207/118/835 | **1199/107/854** | yes |
| 18 | I049 |  | FA_u | `2160 & 0.0016 & 0.0033 & 0.1313 & 1207/118/835 & 0.0000 & 0.6134 \\` | 0.0000 | 0.0000 | 0.0000 | yes |
| 18 | I049 |  | commitment | `2160 & 0.0016 & 0.0033 & 0.1313 & 1207/118/835 & 0.0000 & 0.6134 \\` | 0.6134 | 0.6134 | **0.6046** | yes |
| 19 | I050 |  | KGA regret | `SAR  & 2160 & 0.0017 & 0.0003 & 0.1405 & 1430/0/730   & 0.0005 &` | 0.0017 | 0.0017 | **0.0016** | yes |
| 19 | I050 |  | always-adapt regret | `SAR  & 2160 & 0.0017 & 0.0003 & 0.1405 & 1430/0/730   & 0.0005 &` | 0.0003 | 0.0003 | 0.0003 | yes |
| 19 | I050 |  | always-freeze regret | `2160 & 0.0017 & 0.0003 & 0.1405 & 1430/0/730   & 0.0005 & 0.6620 \\` | 0.1405 | 0.1405 | 0.1405 | yes |
| 19 | I050 |  | A/F/U | `2160 & 0.0017 & 0.0003 & 0.1405 & 1430/0/730   & 0.0005 & 0.6620 \\` | 1430/0/730 | 1430/0/730 | **1432/0/728** | yes |
| 19 | I050 |  | FA_u | `2160 & 0.0017 & 0.0003 & 0.1405 & 1430/0/730   & 0.0005 & 0.6620 \\` | 0.0005 | 0.0005 | 0.0005 | yes |
| 19 | I050 |  | commitment | `2160 & 0.0017 & 0.0003 & 0.1405 & 1430/0/730   & 0.0005 & 0.6620 \\` | 0.6620 | 0.6620 | **0.6630** | yes |
| 24 | I051 |  | statement | `The SAR row of Table~\ref{tab:primary} has an arithmetic explanation and an open causal one.` | S |  |  | yes |
| 24 | I052 |  | always-adapt regret, SAR | `has a paired-oracle regret of only 0.0003 on the recorded CIFAR SAR panel, \del{so` | 0.0003 | 0.0003 | 0.0003 | yes |
| 24 | I053 |  | positive benefit given up | `gave up a positive benefit on 507 of the 730 cells on which it` | 507 | 507 | **505** | yes |
| 24 | I053 |  | cells kept frozen | `positive benefit on 507 of the 730 cells on which it kept the frozen` | 730 | 730 | **728** | yes |
| 24 | I054 |  | share helped by SAR | `than always-adapt, and SAR helped on 89.6\% of these cells.} Causally, nothing in the` | 89.6\% | 89.6\% | 89.6\% | yes |
| 26 | I055 |  | share of the harm at severity 1 (%; Tent / EATA) | `severity~1 accounts for 94\% and 98\% of the total accuracy loss from adapting, while` | 94 / 98 | 94 / 98 | 94 / 98 | yes |
| 26 | I055 |  | mean benefit at severity 5 (Tent / EATA) | `the mean benefit at severity~5 is $+0.24$ and $+0.25$. KGA adopted none of the` | +0.24 / +0.25 | +0.24 / +0.25 | +0.24 / +0.25 | yes |
| 26 | I056 |  | statement | `$+0.24$ and $+0.25$. KGA adopted none of the harmful cells.} \del{net regret reductions over` | S |  |  | yes |
| 26 | I057 |  | design constant or statement | `Figure~\ref{fig:mixture} varies the mixture of helpful and harmful cells within a preserved historical Tent se` | S |  |  | no |
| 28 | I058 |  | Tent reduction vs always_adapt | `paired regret reduction for Tent at $+0.0062$ relative to always-adapt, with a 95\% CI` | +0.0062 | +0.0062 | **+0.0061** | yes |
| 28 | I058 |  | CI | `always-adapt, with a 95\% CI of $[+0.0023, +0.0095]$, and at $+0.1221$ relative to always-freeze,` | +0.0023, +0.0095 | +0.0023, +0.0095 | **+0.0022, +0.0095** | yes |
| 28 | I058 |  | Tent reduction vs always_freeze | `CI of $[+0.0023, +0.0095]$, and at $+0.1221$ relative to always-freeze, with a 95\% CI` | +0.1221 | +0.1221 | **+0.1223** | yes |
| 28 | I058 |  | CI | `always-freeze, with a 95\% CI of $[+0.0630, +0.1777]$. \rev{For EATA the reduction relative to` | +0.0630, +0.1777 | +0.0630, +0.1777 | **+0.0632, +0.1777** | yes |
| 28 | I059 |  | EATA reduction vs always_adapt | `the reduction relative to always-adapt is $+0.0017$, with a 95\% CI of $[-0.0013, +0.0044]$` | +0.0017 | +0.0017 | **+0.0016** | yes |
| 28 | I059 |  | CI | `$+0.0017$, with a 95\% CI of $[-0.0013, +0.0044]$ that includes zero; for SAR it` | -0.0013, +0.0044 | -0.0013, +0.0044 | **-0.0015, +0.0043** | yes |
| 28 | I059 |  | SAR reduction vs always_adapt | `includes zero; for SAR it is $-0.0013$ $[-0.0027, -0.0002]$, against KGA, where the percentile-bootstrap` | -0.0013 | -0.0013 | -0.0013 | yes |
| 28 | I059 |  | CI | `zero; for SAR it is $-0.0013$ $[-0.0027, -0.0002]$, against KGA, where the percentile-bootstrap interval` | -0.0027, -0.0002 | -0.0027, -0.0002 | **-0.0027, -0.0001** | yes |
| 28 | I060 |  | statement | `Both Tent contrasts exclude zero under both (Supplementary Table~S65).}` | S |  |  | yes |
| 28 | I061 |  | stream seed 0 | `(seeds 0--4) the Tent reductions are $+0.0073$, $+0.0063$, $+0.0058$, $+0.0061$, and $+0.0055$, so every` | +0.0073 | +0.0073 | **+0.0069** | yes |
| 28 | I061 |  | stream seed 1 | `0--4) the Tent reductions are $+0.0073$, $+0.0063$, $+0.0058$, $+0.0061$, and $+0.0055$, so every run` | +0.0063 | +0.0063 | **+0.0066** | yes |
| 28 | I061 |  | stream seed 2 | `the Tent reductions are $+0.0073$, $+0.0063$, $+0.0058$, $+0.0061$, and $+0.0055$, so every run is` | +0.0058 | +0.0058 | **+0.0057** | yes |
| 28 | I061 |  | stream seed 3 | `Tent reductions are $+0.0073$, $+0.0063$, $+0.0058$, $+0.0061$, and $+0.0055$, so every run is positive,` | +0.0061 | +0.0061 | +0.0061 | yes |
| 28 | I061 |  | stream seed 4 | `are $+0.0073$, $+0.0063$, $+0.0058$, $+0.0061$, and $+0.0055$, so every run is positive, though what` | +0.0055 | +0.0055 | **+0.0053** | yes |
| 28 | I062 |  | Holm, Tent | `of the family-level sign-flip values equals $0.09375$ for both Tent contrasts. \del{As explained in` | 0.09375 | 0.09375 | 0.09375 | yes |
| 28 | I063 |  | statement | `That is the lowest value six clusters can produce` | S |  |  | yes |
| 45 | I064 |  | p=0.0 | `(0.0,0.00168) (0.1,0.00562) (0.2,0.00952) (0.3,0.01341) (0.4,0.01734) (0.5,0.02122) (0.6,0.02511) (0.7,0.02905` | 0.00168 | 0.00168 | **0.00155** | yes |
| 45 | I064 |  | p=0.1 | `(0.0,0.00168) (0.1,0.00562) (0.2,0.00952) (0.3,0.01341) (0.4,0.01734) (0.5,0.02122) (0.6,0.02511) (0.7,0.02905` | 0.00562 | 0.00562 | **0.00541** | yes |
| 45 | I064 |  | p=0.2 | `(0.0,0.00168) (0.1,0.00562) (0.2,0.00952) (0.3,0.01341) (0.4,0.01734) (0.5,0.02122) (0.6,0.02511) (0.7,0.02905` | 0.00952 | 0.00952 | **0.00922** | yes |
| 45 | I064 |  | p=0.3 | `(0.0,0.00168) (0.1,0.00562) (0.2,0.00952) (0.3,0.01341) (0.4,0.01734) (0.5,0.02122) (0.6,0.02511) (0.7,0.02905` | 0.01341 | 0.01341 | **0.01305** | yes |
| 45 | I064 |  | p=0.4 | `(0.0,0.00168) (0.1,0.00562) (0.2,0.00952) (0.3,0.01341) (0.4,0.01734) (0.5,0.02122) (0.6,0.02511) (0.7,0.02905` | 0.01734 | 0.01735* | **0.01690** | yes |
| 45 | I064 |  | p=0.5 | `(0.0,0.00168) (0.1,0.00562) (0.2,0.00952) (0.3,0.01341) (0.4,0.01734) (0.5,0.02122) (0.6,0.02511) (0.7,0.02905` | 0.02122 | 0.02122 | **0.02070** | yes |
| 45 | I064 |  | p=0.6 | `(0.0,0.00168) (0.1,0.00562) (0.2,0.00952) (0.3,0.01341) (0.4,0.01734) (0.5,0.02122) (0.6,0.02511) (0.7,0.02905` | 0.02511 | 0.02511 | **0.02458** | yes |
| 45 | I064 |  | p=0.7 | `(0.0,0.00168) (0.1,0.00562) (0.2,0.00952) (0.3,0.01341) (0.4,0.01734) (0.5,0.02122) (0.6,0.02511) (0.7,0.02905` | 0.02905 | 0.02905 | **0.02833** | yes |
| 45 | I064 |  | p=0.8 | `(0.0,0.00168) (0.1,0.00562) (0.2,0.00952) (0.3,0.01341) (0.4,0.01734) (0.5,0.02122) (0.6,0.02511) (0.7,0.02905` | 0.03302 | 0.03302 | **0.03232** | yes |
| 45 | I064 |  | p=1.0 | `(0.0,0.00168) (0.1,0.00562) (0.2,0.00952) (0.3,0.01341) (0.4,0.01734) (0.5,0.02122) (0.6,0.02511) (0.7,0.02905` | 0.04079 | 0.04079 | **0.03990** | yes |
| 48 | I065 |  | p=0.0 | `(0.0,0.14970) (0.1,0.13505) (0.2,0.11996) (0.3,0.10420) (0.4,0.08965) (0.5,0.07494) (0.6,0.06009) (0.7,0.04546` | 0.14970 | 0.14970 | **0.15064** | yes |
| 48 | I065 |  | p=0.1 | `(0.0,0.14970) (0.1,0.13505) (0.2,0.11996) (0.3,0.10420) (0.4,0.08965) (0.5,0.07494) (0.6,0.06009) (0.7,0.04546` | 0.13505 | 0.13505 | **0.13600** | yes |
| 48 | I065 |  | p=0.2 | `(0.0,0.14970) (0.1,0.13505) (0.2,0.11996) (0.3,0.10420) (0.4,0.08965) (0.5,0.07494) (0.6,0.06009) (0.7,0.04546` | 0.11996 | 0.11996 | **0.12050** | yes |
| 48 | I065 |  | p=0.3 | `(0.0,0.14970) (0.1,0.13505) (0.2,0.11996) (0.3,0.10420) (0.4,0.08965) (0.5,0.07494) (0.6,0.06009) (0.7,0.04546` | 0.10420 | 0.10420 | **0.10487** | yes |
| 48 | I065 |  | p=0.4 | `(0.0,0.14970) (0.1,0.13505) (0.2,0.11996) (0.3,0.10420) (0.4,0.08965) (0.5,0.07494) (0.6,0.06009) (0.7,0.04546` | 0.08965 | 0.08965 | **0.09011** | yes |
| 48 | I065 |  | p=0.5 | `(0.0,0.14970) (0.1,0.13505) (0.2,0.11996) (0.3,0.10420) (0.4,0.08965) (0.5,0.07494) (0.6,0.06009) (0.7,0.04546` | 0.07494 | 0.07494 | **0.07571** | yes |
| 48 | I065 |  | p=0.6 | `(0.0,0.14970) (0.1,0.13505) (0.2,0.11996) (0.3,0.10420) (0.4,0.08965) (0.5,0.07494) (0.6,0.06009) (0.7,0.04546` | 0.06009 | 0.06009 | **0.06037** | yes |
| 48 | I065 |  | p=0.7 | `(0.0,0.14970) (0.1,0.13505) (0.2,0.11996) (0.3,0.10420) (0.4,0.08965) (0.5,0.07494) (0.6,0.06009) (0.7,0.04546` | 0.04546 | 0.04546 | **0.04534** | yes |
| 48 | I065 |  | p=0.8 | `(0.0,0.14970) (0.1,0.13505) (0.2,0.11996) (0.3,0.10420) (0.4,0.08965) (0.5,0.07494) (0.6,0.06009) (0.7,0.04546` | 0.02951 | 0.02951 | **0.02973** | yes |
| 48 | I065 |  | p=1.0 | `(0.0,0.14970) (0.1,0.13505) (0.2,0.11996) (0.3,0.10420) (0.4,0.08965) (0.5,0.07494) (0.6,0.06009) (0.7,0.04546` | 0.00000 | 0.00000 | 0.00000 | yes |
| 51 | I066 |  | p=0.0 | `(0.0,0.00186) (0.1,0.00174) (0.2,0.00149) (0.3,0.00134) (0.4,0.00117) (0.5,0.00095) (0.6,0.00074) (0.7,0.00057` | 0.00186 | 0.00187* | **0.00156** | yes |
| 51 | I066 |  | p=0.1 | `(0.0,0.00186) (0.1,0.00174) (0.2,0.00149) (0.3,0.00134) (0.4,0.00117) (0.5,0.00095) (0.6,0.00074) (0.7,0.00057` | 0.00174 | 0.00174 | **0.00146** | yes |
| 51 | I066 |  | p=0.2 | `(0.0,0.00186) (0.1,0.00174) (0.2,0.00149) (0.3,0.00134) (0.4,0.00117) (0.5,0.00095) (0.6,0.00074) (0.7,0.00057` | 0.00149 | 0.00149 | **0.00122** | yes |
| 51 | I066 |  | p=0.3 | `(0.0,0.00186) (0.1,0.00174) (0.2,0.00149) (0.3,0.00134) (0.4,0.00117) (0.5,0.00095) (0.6,0.00074) (0.7,0.00057` | 0.00134 | 0.00135* | **0.00109** | yes |
| 51 | I066 |  | p=0.4 | `(0.0,0.00186) (0.1,0.00174) (0.2,0.00149) (0.3,0.00134) (0.4,0.00117) (0.5,0.00095) (0.6,0.00074) (0.7,0.00057` | 0.00117 | 0.00117 | **0.00096** | yes |
| 51 | I066 |  | p=0.5 | `(0.0,0.00186) (0.1,0.00174) (0.2,0.00149) (0.3,0.00134) (0.4,0.00117) (0.5,0.00095) (0.6,0.00074) (0.7,0.00057` | 0.00095 | 0.00095 | **0.00080** | yes |
| 51 | I066 |  | p=0.6 | `(0.0,0.00186) (0.1,0.00174) (0.2,0.00149) (0.3,0.00134) (0.4,0.00117) (0.5,0.00095) (0.6,0.00074) (0.7,0.00057` | 0.00074 | 0.00075* | **0.00065** | yes |
| 51 | I066 |  | p=0.7 | `(0.0,0.00186) (0.1,0.00174) (0.2,0.00149) (0.3,0.00134) (0.4,0.00117) (0.5,0.00095) (0.6,0.00074) (0.7,0.00057` | 0.00057 | 0.00057 | **0.00048** | yes |
| 51 | I066 |  | p=0.8 | `(0.0,0.00186) (0.1,0.00174) (0.2,0.00149) (0.3,0.00134) (0.4,0.00117) (0.5,0.00095) (0.6,0.00074) (0.7,0.00057` | 0.00039 | 0.00039 | **0.00035** | yes |
| 51 | I066 |  | p=1.0 | `(0.0,0.00186) (0.1,0.00174) (0.2,0.00149) (0.3,0.00134) (0.4,0.00117) (0.5,0.00095) (0.6,0.00074) (0.7,0.00057` | 0.00000 | 0.00000 | 0.00000 | yes |
| 55 | I067 |  | design constant or statement | `\caption{Mean oracle regret of always-adapt, always-freeze, and KGA as the harmful fraction $p$ of a construct` | S |  |  | no |
| 55 | I068 |  | statement | `The curve illustrates sensitivity to the mixture of helpful and harmful cells within that saved run; it is not` | S |  |  | yes |
| 63 | I069 |  | design constant or statement | `On this panel the observed inclusion came out close to the 90\% nominal level for all three candidates` | S |  |  | yes |
| 63 | I070 |  | statement | `We measured these as out-of-fold inclusion rates on a benchmark that had already been opened and whose cells a` | S |  |  | yes |
| 63 | I071 |  | statement | `\rev{one false \FREEZE{} for EATA (on a Gaussian-noise cell), one false \ADAPT{} for SAR (on a pixelate cell),` | S |  |  | no |
| 63 | I072 |  | statement | `Section~\ref{sec:calib-value} shows what became of the within-panel inclusion once whole corruption types were` | S |  |  | yes |
| 73 | I073 |  | inclusion | `TENT & 2160 & 0.9000 & 0.9046 & 0.0469 & 0.0483 & 0.6611 &` | 0.9046 | 0.9046 | **0.9088** | yes |
| 73 | I073 |  | mean width | `2160 & 0.9000 & 0.9046 & 0.0469 & 0.0483 & 0.6611 & 0.0000/0.0000 &` | 0.0469 | 0.0469 | **0.0474** | yes |
| 73 | I073 |  | median width | `0.9000 & 0.9046 & 0.0469 & 0.0483 & 0.6611 & 0.0000/0.0000 & 0.0000/0.0000 \\` | 0.0483 | 0.0483 | **0.0478** | yes |
| 73 | I073 |  | commitment | `0.9000 & 0.9046 & 0.0469 & 0.0483 & 0.6611 & 0.0000/0.0000 & 0.0000/0.0000 \\` | 0.6611 | 0.6611 | **0.6583** | yes |
| 73 | I073 |  | FA_u/FA_c | `0.9000 & 0.9046 & 0.0469 & 0.0483 & 0.6611 & 0.0000/0.0000 & 0.0000/0.0000 \\` | 0.0000/0.0000 | 0.0000/0.0000 | 0.0000/0.0000 | yes |
| 73 | I073 |  | FF_u/FF_c | `0.9000 & 0.9046 & 0.0469 & 0.0483 & 0.6611 & 0.0000/0.0000 & 0.0000/0.0000 \\` | 0.0000/0.0000 | 0.0000/0.0000 | **0.0005/0.0030** | yes |
| 74 | I074 |  | inclusion | `EATA & 2160 & 0.9000 & 0.9060 & 0.0387 & 0.0378 & 0.6134 &` | 0.9060 | 0.9060 | **0.9111** | yes |
| 74 | I074 |  | mean width | `2160 & 0.9000 & 0.9060 & 0.0387 & 0.0378 & 0.6134 & 0.0000/0.0000 &` | 0.0387 | 0.0387 | **0.0395** | yes |
| 74 | I074 |  | median width | `0.9000 & 0.9060 & 0.0387 & 0.0378 & 0.6134 & 0.0000/0.0000 & 0.0005/0.0085 \\` | 0.0378 | 0.0378 | **0.0382** | yes |
| 74 | I074 |  | commitment | `0.9000 & 0.9060 & 0.0387 & 0.0378 & 0.6134 & 0.0000/0.0000 & 0.0005/0.0085 \\` | 0.6134 | 0.6134 | **0.6046** | yes |
| 74 | I074 |  | FA_u/FA_c | `0.9000 & 0.9060 & 0.0387 & 0.0378 & 0.6134 & 0.0000/0.0000 & 0.0005/0.0085 \\` | 0.0000/0.0000 | 0.0000/0.0000 | 0.0000/0.0000 | yes |
| 74 | I074 |  | FF_u/FF_c | `0.9000 & 0.9060 & 0.0387 & 0.0378 & 0.6134 & 0.0000/0.0000 & 0.0005/0.0085 \\` | 0.0005/0.0085 | 0.0005/0.0085 | **0.0005/0.0093** | yes |
| 75 | I075 |  | inclusion | `SAR  & 2160 & 0.9000 & 0.8949 & 0.0279 & 0.0277 & 0.6620 &` | 0.8949 | 0.8949 | **0.8986** | yes |
| 75 | I075 |  | mean width | `2160 & 0.9000 & 0.8949 & 0.0279 & 0.0277 & 0.6620 & 0.0005/0.0007 &` | 0.0279 | 0.0279 | **0.0281** | yes |
| 75 | I075 |  | median width | `0.9000 & 0.8949 & 0.0279 & 0.0277 & 0.6620 & 0.0005/0.0007 & 0.0000/-- \\` | 0.0277 | 0.0277 | **0.0280** | yes |
| 75 | I075 |  | commitment | `0.9000 & 0.8949 & 0.0279 & 0.0277 & 0.6620 & 0.0005/0.0007 & 0.0000/-- \\` | 0.6620 | 0.6620 | **0.6630** | yes |
| 75 | I075 |  | FA_u/FA_c | `0.9000 & 0.8949 & 0.0279 & 0.0277 & 0.6620 & 0.0005/0.0007 & 0.0000/-- \\` | 0.0005/0.0007 | 0.0005/0.0007 | 0.0005/0.0007 | yes |
| 75 | I075 |  | FF_u/FF_c | `0.9000 & 0.8949 & 0.0279 & 0.0277 & 0.6620 & 0.0005/0.0007 & 0.0000/-- \\` | 0.0000/-- | 0.0000/-- | 0.0000/-- | yes |
| 84 | I076 |  | statement | `KGA's point regret\del{ (0.0018, mean accuracy 0.7931)} is lower than that of either fixed` | S |  |  | yes |
| 84 | I077 |  | statement | `, and \rev{in this fold assignment} it commits no false adaptation at all` | S |  |  | yes |
| 84 | I078 |  | statement | `The point gate that uses the very same predictions does even better on point regret` | S |  |  | yes |
| 84 | I079 |  | design constant or statement | `, because it adapts whenever $\Dhat > 0$ without any uncertainty margin` | S |  |  | yes |
| 84 | I080 |  | statement | `\rev{have about the regret of always-adapt, adapt falsely on a quarter of the cells, and have no formal calibr` | S |  |  | yes |
| 84 | I081 |  | point rule below KGA in regret | `ImageNet-C panels the point rule had lower regret and more false adaptations than KGA` | S |  | true: 0.038 < 0.181, 0.027 < 0.171, 0.030 < 0.164 | yes |
| 84 | I081 |  | false ADAPT, point rule to KGA | `on CIFAR-10-C the interval reduced false adaptations from 88, 70 and 142 to 0, 0 and 1 for Tent, EATA and SAR.` | 88, 70 and 142 to 0, 0 and 1 | 88, 70 and 142 to 0, 0 and 1 | **90, 67 and 137 to 0, 0 and 1** | yes |
| 86 | I082 |  | KGA below the four gates | `On CIFAR-10-C, KGA had lower regret than each of four simple gates (confidence, entropy, drift and ATC-style a` | S |  | true: Tent 0.181 against 0.791/0.806/12.409/0.385; EATA 0.171 against 0.268/0.301/13.138/0.207; SAR 0.164 against 0.382/0.571/10.559/0.869 | yes |
| 86 | I082, I485 |  | KGA with radius from held-out types above ATC-style gate | `its regret is above that of the ATC-style gate for all three candidates.` | S |  | true: Tent 0.667 against 0.385, EATA 0.793 against 0.207, SAR 1.219 against 0.869 | yes |
| 86 | I083 |  | statement | `with the radius taken from held-out types (Section~\ref{sec:calib-value}), its regret is above that of the ATC` | S |  |  | yes |
| 86 | I084 |  | regret, KGA against closest gate | `is resolved (0.18 against 0.35 percentage points for Tent, 0.16 against 0.20 for EATA and 0.17 against 0.38 fo` | 0.18/0.35 (atc), 0.16/0.20 (atc), 0.17/0.38 (conf) | 0.18/0.35 (atc), 0.16/0.20 (atc), 0.17/0.38 (conf) | **0.18/0.39 (atc), 0.17/0.21 (atc), 0.16/0.38 (conf)** | yes |
| 86 | I084 |  | closest gate: not both intervals exclude zero | `No gap between KGA and the closest gate is resolved` | S |  | true: Tent (atc) +0.205, bootstrap [+0.055, +0.396], t [-0.044, +0.453]; EATA (atc) +0.036, bootstrap [-0.073, +0.109], t [-0.102, +0.175]; SAR (conf) +0.218, b | yes |
| 86 | I085 |  | false ADAPT range of three gates, Tent and EATA; KGA; SAR | `ATC-style gates made 113 to 541 false adaptations for Tent and EATA, where KGA made none, and none for SAR, wh` | 113 to 541; KGA 0, 0; SAR gates 0, 0, 0; KGA 1 | 113 to 541; KGA 0, 0; SAR gates 0, 0, 0; KGA 1 | **121 to 540; KGA 0, 0; SAR gates 0, 0, 0; KGA 1** | yes |
| 86 | I085, I484 |  | ADAPT count of the drift gate | `the drift gate never adapts for Tent and EATA.` | S |  | true: 0 and 0 | yes |
| 86 | I086 |  | gates at KGA's exposure, regret (false ADAPT) | `with each gate adapting on as many cells as KGA, none has lower regret or fewer false adaptations on five of t` | S |  | true: Tent KGA 0.181 (0), conf 1.424 (159), ent 1.748 (179), drift 12.612 (642), atc 0.506 (80); EATA KGA 0.171 (0), conf 0.470 (77), ent 0.523 (91), drift 12.7 | yes |
| 86 | I087 |  | tuned balance-drop threshold against KGA | `a threshold on the drop in prediction balance, tuned after the fact on the other corruption types, for all thr` | S |  | true: 0.055 against 0.181, false 78, 0.026 against 0.171, false 68, 0.026 against 0.164, false 106 | yes |
| 88 | I088 |  | statement or design | `\rev{Table~\ref{tab:baselines}} also shows the main weakness of the interval gate on this panel. Within` | S |  |  | yes |
| 88 | I089 |  | statement or design | `Within a scoring fold the residual radius is a constant, so KGA is effectively` | S |  |  | yes |
| 88 | I090 |  | regret, margin 0.02 / KGA (points) | `a constant $\pm 0.02$ margin has slightly lower regret (0.15 against 0.18 percentage points),` | 0.15 / 0.18 | 0.15 / 0.18 | **0.16 / 0.18** | yes |
| 88 | I090 |  | errors | `with one false \FREEZE{} where KGA makes none. Across the six CIFAR-10-C and ImageNet-C` | fA 0, fF 1; KGA fA 0, fF 0 | fA 0, fF 1; KGA fA 0, fF 0 | **fA 1, fF 2; KGA fA 0, fF 1** | no |
| 88 | I091 |  | panels on which margin 0.02 has lower regret, six panels | `Across the six CIFAR-10-C and ImageNet-C panels that margin has lower regret than KGA` | 3 of 6 | 3 of 6 | 3 of 6 | yes |
| 88 | I091 |  | same, CIFAR-10-C part only | `has lower regret than KGA on three and higher regret on three (Supplementary Section~S20.2).}` | (1 of 3, Tent; not printed) | 1 of 3 (Tent) | 1 of 3 (Tent) | yes |
| 90 | I092 |  | statement or design | `\rev{The practical advantage of the calibrated radius is therefore narrow. It sets the scale` | S |  |  | yes |
| 90 | I093 |  | median radius, six panels | `the median radius ranges from 0.013 to 0.359 across those panels, and carries a` | 0.013--0.359 | 0.014--0.356* | **0.014--0.356** | yes |
| 90 | I093 |  | same, CIFAR-10-C part only | `which matters because the median radius ranges from 0.013 to 0.359 across those panels,` | (0.013--0.024; from Table S35) | 0.014--0.024* | **0.014--0.024** | yes |
| 90 | I094 |  | smallest overlap of KGA and top-k (%) | `the point rule selects at least 98.8\% of the same CIFAR-10-C cells, with false-\ADAPT{}` | 98.8 | 98.80 | **98.43** | yes |
| 90 | I094 |  | largest difference in false ADAPT | `with false-\ADAPT{} counts that differ by at most one and nearly the same regret` | 1 | 1 | **4** | no |
| 90 | I094 |  | largest difference in regret (points) | `counts that differ by at most one and nearly the same regret (Supplementary Table~S42).}` | nearly the same | 0.002* | 0.003 | yes |
| 92 | I012, I516 |  | break-even range, per-seed | `KGA has the lower loss only above $\lambda = 5.5$--$11.4$ in that table's per-seed study and above 2.3--7.5` | 5.5--11.4 | 5.3--11.5* | **5.6--12.4** | yes |
| 92 | I095 |  | panels on which the point rule is lower at weight 1 | `the point rule has the lower loss at $\lambda = 1$ on all nine` | 9 of 9 | 9 of 9 | 9 of 9 | yes |
| 92 | I096 |  | break-even weight, CIFAR-10-C | `KGA has the lower loss only above $\lambda = 5.5$--$11.4$ in that table's per-seed` | 5.5--11.4 | 5.3--11.5* | **5.6--12.4** | yes |
| 92 | I097 |  | weight 5: no interval excludes zero | `In the pooled-seed study every CIFAR-10-C interval for KGA against the point rule includes zero at the primary` | S |  | true: Tent constant +0.047, bootstrap [-0.192, +0.242], t [-0.269, +0.364]; Tent scaled +0.170, bootstrap [-0.040, +0.424], t [-0.170, +0.510]; EATA constant -0 | yes |
| 92 | I098 |  | loss difference at weight 20 | `At weight 20 KGA with the scaled radius is lower by 0.94, 0.30 and 0.58 percentage points for Tent, EATA and S` | 0.94, 0.30, 0.58 | 0.94, 0.30, 0.58 | **0.90, 0.32, 0.58** | yes |
| 92 | I098 |  | scaled radius, weight 20 | `the percentile-bootstrap interval over six corruption types excludes zero and a $t$ interval does not.` | S |  | FALSE: Tent +0.905, bootstrap [+0.157, +1.913], t [-0.418, +2.228]; EATA +0.321, bootstrap [+0.123, +0.556], t [+0.001, +0.640]; SAR +0.578, bootstrap [+0.028,  | no |
| 92 | I099 |  | constant radius, weight 20: bootstrap excludes zero, t does not, Tent only | `With the constant radius, which the primary results use, the same holds for Tent only` | S |  | FALSE: Tent +0.786, bootstrap [+0.045, +1.715], t [-0.448, +2.020]; EATA +0.259, bootstrap [+0.037, +0.520], t [-0.093, +0.611]; SAR +0.534, bootstrap [-0.069,  | no |
| 92 | I100 |  | cost-weighted gate, scaled radius | `lower loss than the point rule and both KGA gates for all three CIFAR-10-C candidates` | S |  | FALSE: Tent w=5: 0.078 against 0.269/0.221/0.099; Tent w=20: 0.105 against 1.007/0.221/0.102; EATA w=5: 0.062 against 0.113/0.151/0.087; EATA w=20: 0.085 agains | no |
| 92 | I100 |  | no contrast resolved | `(none resolved; for SAR at $\lambda = 5$ a tuned margin was lower still)` | S |  | FALSE: 18 contrasts, 1 with both intervals excluding zero, 10 with the bootstrap only; eata w=20 point_rule minus cost_weighted_scaled: both_exclude_zero | no |
| 92 | I100 |  | tuned margin lower for SAR at weight 5 | `(none resolved; for SAR at $\lambda = 5$ a tuned margin was lower still)` | S |  | true: 0.047 against 0.050 | yes |
| 92 | I101 |  | KGA against margin 0.02, random cells: weight above which KGA is lower | `KGA has the higher loss at every $\lambda$ on CIFAR-10-C Tent and the lower` | Tent never lower; EATA always lower; SAR always lower | Tent never lower; EATA always lower; SAR always lower | **Tent 146.9; EATA always lower; SAR always lower** | no |
| 92 | I367, I516 |  | break-even range, pooled-seed | `KGA has the lower loss only above $\lambda = 5.5$--$11.4$ in that table's per-seed study and above 2.3--7.5` | 2.3--7.5 | 2.3--7.5 | **1.5--6.9** | yes |
| 102 | I102 |  | regret | `Always Adapt & 0.0080 & 0.7869 & 0.334 & 1.000 & 2160 & 0` | 0.0080 | 0.0080 | **0.0079** | yes |
| 102 | I102 |  | mean acc. | `Always Adapt & 0.0080 & 0.7869 & 0.334 & 1.000 & 2160 & 0` | 0.7869 | 0.7869 | **0.7871** | yes |
| 102 | I102 |  | FA_u | `Adapt & 0.0080 & 0.7869 & 0.334 & 1.000 & 2160 & 0 &` | 0.334 | 0.334 | **0.333** | yes |
| 102 | I102 |  | commitment | `0.0080 & 0.7869 & 0.334 & 1.000 & 2160 & 0 & 0 \\` | 1.000 | 1.000 | 1.000 | yes |
| 102 | I102 |  | ADAPT | `0.0080 & 0.7869 & 0.334 & 1.000 & 2160 & 0 & 0 \\` | 2160 | 2160 | 2160 | yes |
| 102 | I102 |  | FREEZE | `0.0080 & 0.7869 & 0.334 & 1.000 & 2160 & 0 & 0 \\` | 0 | 0 | 0 | yes |
| 102 | I102 |  | ABSTAIN | `0.0080 & 0.7869 & 0.334 & 1.000 & 2160 & 0 & 0 \\` | 0 | 0 | 0 | yes |
| 103 | I103 |  | regret | `Always Freeze & 0.1239 & 0.6709 & 0.000 & 1.000 & 0 & 2160` | 0.1239 | 0.1239 | **0.1241** | yes |
| 103 | I103 |  | mean acc. | `Always Freeze & 0.1239 & 0.6709 & 0.000 & 1.000 & 0 & 2160` | 0.6709 | 0.6709 | 0.6709 | yes |
| 103 | I103 |  | FA_u | `Freeze & 0.1239 & 0.6709 & 0.000 & 1.000 & 0 & 2160 &` | 0.000 | 0.000 | 0.000 | yes |
| 103 | I103 |  | commitment | `0.1239 & 0.6709 & 0.000 & 1.000 & 0 & 2160 & 0 \\` | 1.000 | 1.000 | 1.000 | yes |
| 103 | I103 |  | ADAPT | `0.1239 & 0.6709 & 0.000 & 1.000 & 0 & 2160 & 0 \\` | 0 | 0 | 0 | yes |
| 103 | I103 |  | FREEZE | `0.1239 & 0.6709 & 0.000 & 1.000 & 0 & 2160 & 0 \\` | 2160 | 2160 | 2160 | yes |
| 103 | I103 |  | ABSTAIN | `0.1239 & 0.6709 & 0.000 & 1.000 & 0 & 2160 & 0 \\` | 0 | 0 | 0 | yes |
| 104 | I104 |  | regret | `Confidence increase & 0.0080 & 0.7869 & 0.250 & 1.000 & 1834 & 326` | 0.0080 | 0.0080 | **0.0079** | yes |
| 104 | I104 |  | mean acc. | `Confidence increase & 0.0080 & 0.7869 & 0.250 & 1.000 & 1834 & 326` | 0.7869 | 0.7869 | **0.7871** | yes |
| 104 | I104 |  | FA_u | `increase & 0.0080 & 0.7869 & 0.250 & 1.000 & 1834 & 326 &` | 0.250 | 0.250 | 0.250 | yes |
| 104 | I104 |  | commitment | `0.0080 & 0.7869 & 0.250 & 1.000 & 1834 & 326 & 0 \\` | 1.000 | 1.000 | 1.000 | yes |
| 104 | I104 |  | ADAPT | `0.0080 & 0.7869 & 0.250 & 1.000 & 1834 & 326 & 0 \\` | 1834 | 1834 | **1833** | yes |
| 104 | I104 |  | FREEZE | `0.0080 & 0.7869 & 0.250 & 1.000 & 1834 & 326 & 0 \\` | 326 | 326 | **327** | yes |
| 104 | I104 |  | ABSTAIN | `0.0080 & 0.7869 & 0.250 & 1.000 & 1834 & 326 & 0 \\` | 0 | 0 | 0 | yes |
| 105 | I105 |  | regret | `Entropy decrease & 0.0081 & 0.7868 & 0.249 & 1.000 & 1812 & 348` | 0.0081 | 0.0081 | 0.0081 | yes |
| 105 | I105 |  | mean acc. | `Entropy decrease & 0.0081 & 0.7868 & 0.249 & 1.000 & 1812 & 348` | 0.7868 | 0.7868 | **0.7870** | yes |
| 105 | I105 |  | FA_u | `decrease & 0.0081 & 0.7868 & 0.249 & 1.000 & 1812 & 348 &` | 0.249 | 0.249 | **0.248** | yes |
| 105 | I105 |  | commitment | `0.0081 & 0.7868 & 0.249 & 1.000 & 1812 & 348 & 0 \\` | 1.000 | 1.000 | 1.000 | yes |
| 105 | I105 |  | ADAPT | `0.0081 & 0.7868 & 0.249 & 1.000 & 1812 & 348 & 0 \\` | 1812 | 1812 | 1812 | yes |
| 105 | I105 |  | FREEZE | `0.0081 & 0.7868 & 0.249 & 1.000 & 1812 & 348 & 0 \\` | 348 | 348 | 348 | yes |
| 105 | I105 |  | ABSTAIN | `0.0081 & 0.7868 & 0.249 & 1.000 & 1812 & 348 & 0 \\` | 0 | 0 | 0 | yes |
| 106 | I106 |  | regret | `Point benefit (same prediction) & 0.0004 & 0.7945 & 0.041 & 1.000 & 1471` | 0.0004 | 0.0004 | 0.0004 | yes |
| 106 | I106 |  | mean acc. | `benefit (same prediction) & 0.0004 & 0.7945 & 0.041 & 1.000 & 1471 &` | 0.7945 | 0.7945 | **0.7946** | yes |
| 106 | I106 |  | FA_u | `prediction) & 0.0004 & 0.7945 & 0.041 & 1.000 & 1471 & 689 &` | 0.041 | 0.041 | **0.042** | yes |
| 106 | I106 |  | commitment | `0.0004 & 0.7945 & 0.041 & 1.000 & 1471 & 689 & 0 \\` | 1.000 | 1.000 | 1.000 | yes |
| 106 | I106 |  | ADAPT | `0.0004 & 0.7945 & 0.041 & 1.000 & 1471 & 689 & 0 \\` | 1471 | 1471 | **1467** | yes |
| 106 | I106 |  | FREEZE | `0.0004 & 0.7945 & 0.041 & 1.000 & 1471 & 689 & 0 \\` | 689 | 689 | **693** | yes |
| 106 | I106 |  | ABSTAIN | `0.0004 & 0.7945 & 0.041 & 1.000 & 1471 & 689 & 0 \\` | 0 | 0 | 0 | yes |
| 107 | I107 |  | regret | `Current KGA & 0.0018 & 0.7931 & 0.000 & 0.661 & 1094 & 334` | 0.0018 | 0.0018 | 0.0018 | yes |
| 107 | I107 |  | mean acc. | `Current KGA & 0.0018 & 0.7931 & 0.000 & 0.661 & 1094 & 334` | 0.7931 | 0.7931 | **0.7932** | yes |
| 107 | I107 |  | FA_u | `KGA & 0.0018 & 0.7931 & 0.000 & 0.661 & 1094 & 334 &` | 0.000 | 0.000 | 0.000 | yes |
| 107 | I107 |  | commitment | `0.0018 & 0.7931 & 0.000 & 0.661 & 1094 & 334 & 732 \\` | 0.661 | 0.661 | **0.658** | yes |
| 107 | I107 |  | ADAPT | `0.0018 & 0.7931 & 0.000 & 0.661 & 1094 & 334 & 732 \\` | 1094 | 1094 | 1094 | yes |
| 107 | I107 |  | FREEZE | `0.0018 & 0.7931 & 0.000 & 0.661 & 1094 & 334 & 732 \\` | 334 | 334 | **328** | yes |
| 107 | I107 |  | ABSTAIN | `0.0018 & 0.7931 & 0.000 & 0.661 & 1094 & 334 & 732 \\` | 732 | 732 | **738** | yes |
| 180 | I108 |  | statement | `Table~\ref{tab:calibvalue} does not show a general advantage for calibration.` | S |  |  | yes |
| 180 | I109 |  | Tent point | `calibration brings the loss down from 0.2867 percentage points under point prediction, and from` | 0.2867 | 0.2867 | **0.2687** | yes |
| 180 | I109 |  | Tent margin | `points under point prediction, and from 0.2264 under the tuned margin, to 0.1429. \rev{Both` | 0.2264 | 0.2264 | **0.2294** | yes |
| 180 | I109 |  | Tent scaled | `0.2264 under the tuned margin, to 0.1429. \rev{Both differences have 95\% intervals over the` | 0.1429 | 0.1429 | **0.0989** | yes |
| 180 | I110 |  | design constant or statement | `\rev{Both differences have 95\% intervals over the six corruption types that include zero.}` | S |  |  | yes |
| 180 | I111 |  | Tent scaled | `is only modestly below point ranking (0.1429 against 0.1610). On CIFAR EATA and SAR` | 0.1429 | 0.1429 | **0.0989** | yes |
| 180 | I111 |  | point at matched exposure | `modestly below point ranking (0.1429 against 0.1610). On CIFAR EATA and SAR simple margins` | 0.1610 | 0.1610 | **0.1032** | yes |
| 180 | I112 |  | statement | `On CIFAR EATA and SAR simple margins do better, and in the other cohorts either point or margin policies win.` | S |  |  | yes |
| 182 | I113 |  | statement | `The favorable Tent comparison is a point estimate over six observed corruption types, and it is sensitive to t` | S |  |  | no |
| 182 | I114 |  | statement | `not a multiplicity-adjusted discovery (Supplementary Section S18).} \rev{The bootstrap ranges are in Supplemen` | S |  |  | yes |
| 184 | I115 |  | statement | `Interval inclusion is where the limits show most clearly.` | S |  |  | yes |
| 184 | I116 |  | lowest / highest inclusion | `Nominal 90\% constant-cell intervals include only 50.51--60.69\% of the held-out CIFAR benefits, and neither` | 50.51--60.69\% | 50.51--60.69\% | **48.80--61.53\%** | yes |
| 184 | I117 |  | statement or design | `\rev{We crossed the factors in which this study differs from the primary panel of` | S |  |  | yes |
| 184 | I118 |  | mean loss of inclusion (points) | `lowered inclusion by 25.1, 31.8 and 41.2 percentage points for Tent, EATA and SAR;` | 25.1, 31.8, 41.2 | 25.1, 31.8, 41.2 | **25.5, 31.5, 40.9** | yes |
| 184 | I118 |  | largest effect, types held out | `moved it by at most 2.3 and 4.6 points. The radius hardly moved, while` | regressor 2.3 (SAR), pipeline 4.6 (SAR) | regressor 2.4 (SAR), pipeline 4.5 (SAR)* | **regressor 1.4 (SAR), pipeline 3.3 (SAR)** | yes |
| 184 | I119 |  | ratio of the errors | `while the prediction error on the unseen type grew three- to sixfold. By type,` | three- to sixfold | 3.13--6.20 | **3.13--6.14** | yes |
| 184 | I120 |  | range over the 18 pairs (%) | `inclusion ranged from about 20--27\%, depending on the platform, to 96.7\% and was below` | 26.7 to 96.7 | 26.7 to 96.7 | **20.8 to 95.3** | no |
| 184 | I120 |  | pairs below 90% | `was below 90\% for 16 of 18 candidate--type pairs (Supplementary Table~S41), and false \ADAPT{}` | 16 of 18 | 16 of 18 | 16 of 18 | yes |
| 184 | I120 |  | largest false ADAPT share of a pair (%) | `false \ADAPT{} decisions were at most 0.56\% of cells (SAR on pixelate; 95\% bootstrap` | 0.56 | 0.56 | **0.28** | no |
| 184 | I120 |  | pairs with false ADAPT | `(SAR on pixelate; 95\% bootstrap interval 0--1.39\%; Supplementary Section~S20.8). Decision errors remained ra` | SAR pixelate, 0--1.39 | EATA jpeg_compression: 1/149 (u 0.28% [0.00, 0.83], c 0.67% [0.0, 2.4]); SAR pixelate: 2/233 (u 0.56% [0.00, 1.39], c 0.86% [0.0, 2.3]) | **EATA jpeg_compression: 1/152 (u 0.28% [0.00, 0.83], c 0.66% [0.0, 2.3]); SAR pixelate: 1/224 (u 0.28% [0.00, 0.83], c 0.45% [0.0, 1.6])** | no |
| 184 | I121 |  | wrong commitments / commitments (all cells) | `with 5 wrong-direction commitments among about 2,900 missed cells, because the missed benefits were` | 5 / 4,219 | 5 / 4,219 | **4 / 4,206** | yes |
| 184 | I121 |  | missed cells | `among about 2,900 missed cells, because the missed benefits were large; this is a` | about 2,900 | 2,904 | **2,934** | yes |
| 184 | I122 |  | statement | `Every arm that calibrates on independently held-out environments abstains, because this split offers no calibr` | S |  |  | yes |
| 184 | I123 |  | design constant or statement | `The 10\% conditional group-risk arm abstains throughout as well` | S |  |  | yes |
| 184 | I124 |  | statement or design | `\rev{, because the calibration partitions hold too few groups}. \del{These are limits of information` | S |  |  | yes |
| 184 | I125 |  | design constant or statement | `The 20\% sensitivity does select some CIFAR updates, but its held-out group error rates differ materially from` | S |  |  | yes |
| 186 | I126 |  | number 1 of 6 in the sentence | `types held out of the fit gave pooled inclusion of 88.1, 88.1 and 91.7\% on the unseen type for Tent, EATA and` | 88.1 | 88.1 | **87.9** | yes |
| 186 | I126 |  | number 2 of 6 in the sentence | `types held out of the fit gave pooled inclusion of 88.1, 88.1 and 91.7\% on the unseen type for Tent, EATA and` | 88.1 | 88.1 | 88.1 | yes |
| 186 | I126 |  | number 3 of 6 in the sentence | `types held out of the fit gave pooled inclusion of 88.1, 88.1 and 91.7\% on the unseen type for Tent, EATA and` | 91.7 | 91.7 | 91.7 | yes |
| 186 | I126 |  | number 4 of 6 in the sentence | `types held out of the fit gave pooled inclusion of 88.1, 88.1 and 91.7\% on the unseen type for Tent, EATA and` | 50--100 | 50--100 | 50--100 | yes |
| 186 | I126 |  | number 5 of 6 in the sentence | `types held out of the fit gave pooled inclusion of 88.1, 88.1 and 91.7\% on the unseen type for Tent, EATA and` | 50.5--60.7 | 50.5--60.7 | **48.8--61.5** | yes |
| 186 | I126 |  | number 6 of 6 in the sentence | `types held out of the fit gave pooled inclusion of 88.1, 88.1 and 91.7\% on the unseen type for Tent, EATA and` | 9 | 9 | **4** | yes |
| 186 | I127 |  | number 1 of 3 in the sentence | `Its regret rose to 0.58, 0.85 and 1.35 percentage points, above the ATC-style gate for all three candidates (n` | 0.58 | 0.58 | **0.67** | no |
| 186 | I127 |  | number 2 of 3 in the sentence | `Its regret rose to 0.58, 0.85 and 1.35 percentage points, above the ATC-style gate for all three candidates (n` | 0.85 | 0.85 | **0.79** | no |
| 186 | I127 |  | number 3 of 3 in the sentence | `Its regret rose to 0.58, 0.85 and 1.35 percentage points, above the ATC-style gate for all three candidates (n` | 1.35 | 1.35 | **1.22** | no |
| 186 | I128 |  | statement | `the same design had lower regret than both fixed policies for Tent (resolved) and SAR (not resolved against al` | S |  |  | no |
| 186 | I129 |  | statement | `Results favorable to KGA were sought in that campaign, its SAR configuration is not the reference one, and acc` | S |  |  | yes |
| 188 | I130 |  | statement | `With the type held out, the point rule had lower regret than KGA, both fixed policies and each of the four gat` | S |  |  | yes |
| 188 | I131 |  | statement | `The interval buys fewer false adaptations (Supplementary Table~S66).` | S |  |  | yes |
| 188 | I132 |  | number 1 of 7 in the sentence | `On the six types the point rule made them on 4.7, 3.0 and 6.3\% of cells for Tent, EATA and SAR, and on 11.9, ` | 4.7 | 4.7 | **5.4** | yes |
| 188 | I132 |  | number 2 of 7 in the sentence | `On the six types the point rule made them on 4.7, 3.0 and 6.3\% of cells for Tent, EATA and SAR, and on 11.9, ` | 3.0 | 3.0 | **3.2** | yes |
| 188 | I132 |  | number 3 of 7 in the sentence | `On the six types the point rule made them on 4.7, 3.0 and 6.3\% of cells for Tent, EATA and SAR, and on 11.9, ` | 6.3 | 6.3 | **6.8** | yes |
| 188 | I132 |  | number 4 of 7 in the sentence | `On the six types the point rule made them on 4.7, 3.0 and 6.3\% of cells for Tent, EATA and SAR, and on 11.9, ` | 11.9 | 11.9 | **13.3** | yes |
| 188 | I132 |  | number 5 of 7 in the sentence | `On the six types the point rule made them on 4.7, 3.0 and 6.3\% of cells for Tent, EATA and SAR, and on 11.9, ` | 6.1 | 6.1 | **6.7** | yes |
| 188 | I132 |  | number 6 of 7 in the sentence | `On the six types the point rule made them on 4.7, 3.0 and 6.3\% of cells for Tent, EATA and SAR, and on 11.9, ` | 17.8 | 17.8 | **18.9** | yes |
| 188 | I132 |  | number 7 of 7 in the sentence | `On the six types the point rule made them on 4.7, 3.0 and 6.3\% of cells for Tent, EATA and SAR, and on 11.9, ` | 0.8--3.1 | 0.8--3.1 | **2.6--3.9** | yes |
| 188 | I133 |  | number 1 of 1 in the sentence | `KGA with the radius from held-out types adapts on a subset of the same cells and made none on any type (reduct` | 3 | 3 | **4** | yes |
| 188 | I134 |  | number 1 of 3 in the sentence | `The point prediction had the wrong sign on only 7.9, 6.7 and 9.6\% of the six-type cells; KGA abstains more of` | 7.9 | 7.9 | **8.5** | yes |
| 188 | I134 |  | number 2 of 3 in the sentence | `The point prediction had the wrong sign on only 7.9, 6.7 and 9.6\% of the six-type cells; KGA abstains more of` | 6.7 | 6.7 | **7.3** | yes |
| 188 | I134 |  | number 3 of 3 in the sentence | `The point prediction had the wrong sign on only 7.9, 6.7 and 9.6\% of the six-type cells; KGA abstains more of` | 9.6 | 9.6 | **10.0** | yes |
| 198 | I135 |  | point | `EATA / corruption & 2160 & 0.1077 & 0.0663 & 0.1556 & 0.0914 &` | 0.1077 | 0.1077 | **0.1134** | yes |
| 198 | I135 |  | margin | `corruption & 2160 & 0.1077 & 0.0663 & 0.1556 & 0.0914 & 54.35\% &` | 0.0663 | 0.0663 | **0.0666** | yes |
| 198 | I135 |  | constant | `2160 & 0.1077 & 0.0663 & 0.1556 & 0.0914 & 54.35\% & 51.67\% \\` | 0.1556 | 0.1556 | **0.1506** | yes |
| 198 | I135 |  | scaled | `2160 & 0.1077 & 0.0663 & 0.1556 & 0.0914 & 54.35\% & 51.67\% \\` | 0.0914 | 0.0914 | **0.0875** | yes |
| 198 | I135 |  | inclusion C | `2160 & 0.1077 & 0.0663 & 0.1556 & 0.0914 & 54.35\% & 51.67\% \\` | 54.35\% | 54.35\% | **53.84\%** | yes |
| 198 | I135 |  | inclusion S | `2160 & 0.1077 & 0.0663 & 0.1556 & 0.0914 & 54.35\% & 51.67\% \\` | 51.67\% | 51.67\% | **50.42\%** | yes |
| 199 | I136 |  | point | `SAR / corruption & 2160 & 0.1677 & 0.0465 & 0.1291 & 0.0844 &` | 0.1677 | 0.1677 | **0.1678** | yes |
| 199 | I136 |  | margin | `corruption & 2160 & 0.1677 & 0.0465 & 0.1291 & 0.0844 & 50.51\% &` | 0.0465 | 0.0465 | 0.0465 | yes |
| 199 | I136 |  | constant | `2160 & 0.1677 & 0.0465 & 0.1291 & 0.0844 & 50.51\% & 48.19\% \\` | 0.1291 | 0.1291 | **0.1350** | yes |
| 199 | I136 |  | scaled | `2160 & 0.1677 & 0.0465 & 0.1291 & 0.0844 & 50.51\% & 48.19\% \\` | 0.0844 | 0.0844 | **0.0813** | yes |
| 199 | I136 |  | inclusion C | `2160 & 0.1677 & 0.0465 & 0.1291 & 0.0844 & 50.51\% & 48.19\% \\` | 50.51\% | 50.51\% | **48.80\%** | yes |
| 199 | I136 |  | inclusion S | `2160 & 0.1677 & 0.0465 & 0.1291 & 0.0844 & 50.51\% & 48.19\% \\` | 48.19\% | 48.19\% | **45.37\%** | yes |
| 200 | I137 |  | point | `Tent / corruption & 2160 & 0.2867 & 0.2264 & 0.2150 & 0.1429 &` | 0.2867 | 0.2867 | **0.2687** | yes |
| 200 | I137 |  | margin | `corruption & 2160 & 0.2867 & 0.2264 & 0.2150 & 0.1429 & 60.69\% &` | 0.2264 | 0.2264 | **0.2294** | yes |
| 200 | I137 |  | constant | `2160 & 0.2867 & 0.2264 & 0.2150 & 0.1429 & 60.69\% & 58.24\% \\` | 0.2150 | 0.2150 | **0.2212** | yes |
| 200 | I137 |  | scaled | `2160 & 0.2867 & 0.2264 & 0.2150 & 0.1429 & 60.69\% & 58.24\% \\` | 0.1429 | 0.1429 | **0.0989** | yes |
| 200 | I137 |  | inclusion C | `2160 & 0.2867 & 0.2264 & 0.2150 & 0.1429 & 60.69\% & 58.24\% \\` | 60.69\% | 60.69\% | **61.53\%** | yes |
| 200 | I137 |  | inclusion S | `2160 & 0.2867 & 0.2264 & 0.2150 & 0.1429 & 60.69\% & 58.24\% \\` | 58.24\% | 58.24\% | **57.73\%** | yes |
| 216 | I138 |  | number 1 of 2 in the sentence | `its inclusion ranged from 50 to 100\% by corruption type, and its regret is higher` | 50 | 50 | 50 | yes |
| 216 | I138 |  | number 2 of 2 in the sentence | `its inclusion ranged from 50 to 100\% by corruption type, and its regret is higher` | 100 | 100 | 100 | yes |
| 222 | I139 |  | inclusion range | `SAR & $3 \times 2{,}160$ & 89.5--90.6 & 2 / 4,183 & Table~\ref{tab:inclusion} \\` | 89.5--90.6 | 89.5--90.6 | **89.9--91.1** | yes |
| 222 | I139 |  | wrong / committed | `SAR & $3 \times 2{,}160$ & 89.5--90.6 & 2 / 4,183 & Table~\ref{tab:inclusion} \\` | 2 / 4,183 | 2 / 4,183 | **3 / 4,160** | yes |
| 223 | I140 |  | number | `EATA, SAR & $3 \times 2{,}160$ & 90.0--90.4 & 5 / 4,156 & Suppl.\ Table~S53 \\` | 90.0--90.4 & 5 / 4,156 | 90.0--90.4 & 5 / 4,156 | **90.0--90.6 & 3 / 4,163** | yes |
| 224 | I141 |  | number | `EATA, SAR & $3 \times 2{,}160$ & 89.4--90.9 & 5 / 4,171 & Suppl.\ Table~S53 \\` | 89.4--90.9 & 5 / 4,171 | 89.4--90.9 & 5 / 4,171 | **89.1--91.1 & 2 / 4,149** | yes |
| 225 | I142 |  | number | `EATA, SAR & $3 \times 2{,}160$ & 88.4--89.7 & 4 / 4,163 & Suppl.\ Table~S53 \\` | 88.4--89.7 & 4 / 4,163 | 88.4--89.7 & 4 / 4,163 | **88.1--89.8 & 5 / 4,176** | yes |
| 226 | I143 |  | number | `EATA, SAR & $3 \times 2{,}160$ & 86.1--91.4 & 7 / 3,797 & Suppl.\ Table~S53 \\` | 86.1--91.4 & 7 / 3,797 | 86.1--91.4 & 7 / 3,797 | **86.9--91.2 & 5 / 3,797** | yes |
| 234 | I144 |  | Table 12: inclusion (%) | `Corruption type (radius from seen types) & CIFAR-10-C; Tent, EATA, SAR & $3 \times` | 50.5--60.7 | 50.5--60.7 | **48.8--61.5** | yes |
| 234 | I144 |  | Table 12: wrong / commitments | `$3 \times 2{,}160$ & 50.5--60.7 & 5 / 4,219 & Table~\ref{tab:calibvalue}, Suppl.\ Table~S41 \\` | 5 / 4,219 | 5 / 4,219 | **4 / 4,206** | yes |
| 235 | I145 |  | number 1 of 3 in the sentence | `Corruption type, radius from held-out types & CIFAR-10-C; Tent, EATA, SAR & $3 \times 2{,}160$ & 88.1--91.7 & ` | 88.1--91.7 | 88.1--91.7 | **87.9--91.7** | yes |
| 235 | I145 |  | number 2 of 3 in the sentence | `Corruption type, radius from held-out types & CIFAR-10-C; Tent, EATA, SAR & $3 \times 2{,}160$ & 88.1--91.7 & ` | 0 | 0 | 0 | yes |
| 235 | I145 |  | number 3 of 3 in the sentence | `Corruption type, radius from held-out types & CIFAR-10-C; Tent, EATA, SAR & $3 \times 2{,}160$ & 88.1--91.7 & ` | 2,655 | 2,655 | **2,665** | yes |
| 237 | I146 |  | number | `EATA, SAR & $3 \times 2{,}160$ & 10.5--51.6 & 228 / 4,534 & Suppl.\ Table~S52 \\` | 10.5--51.6 & 228 / 4,534 | 10.5--51.6 & 228 / 4,534 | **9.0--51.7 & 230 / 4,537** | yes |
| 239 | I147 |  | number | `EATA, SAR & $3 \times 2{,}160$ & 38.9--89.0 & 131 / 3,983 & Suppl.\ Table~S53 \\` | 38.9--89.0 & 131 / 3,983 | 38.9--89.0 & 131 / 3,983 | **35.1--89.3 & 129 / 3,983** | yes |
| 247 | I148 |  | number | `the first group pooled inclusion on CIFAR-10-C was 86.1--91.4\%, but with large batches held out it` | was 86.1--91.4\% | was 86.1--91.4\% | **was 86.9--91.2\%** | yes |
| 247 | I148 |  | number | `with large batches held out it was 76.2\% for Tent and 71.1\% for EATA. On ImageNet-C` | 76.2\% for Tent | 76.2\% for Tent | **73.9\% for Tent** | yes |
| 247 | I148 |  | number | `out it was 76.2\% for Tent and 71.1\% for EATA. On ImageNet-C the nuisance factors were` | 71.1\% for EATA | 71.1\% for EATA | **70.7\% for EATA** | yes |
| 247 | I149 |  | statement or constant of the design | `In the third group coverage failed, except for SAR with adaptation strength held out, the radius` | S |  |  | yes |
| 247 | I150 |  | number | `coverage: for SAR at severity 1, 224 of 1,080 \ADAPT{} decisions were wrong. Covering the missing` | 224 of 1,080 \ADAPT{} | 224 of 1,080 \ADAPT{} | 224 of 1,080 \ADAPT{} | yes |
| 247 | I151 |  | statement or constant of the design | `Covering the missing severity through three other corruption types helped only in part (Supplementary Table~S6` | S |  |  | yes |
| 247 | I152 |  | number | `inclusion over 20 splits rose from 75.0 to 96.2\% for EATA and from 16.9 to 83.3\%` | from 75.0 to 96.2\% for EATA | from 75.0 to 96.2\% for EATA | **from 83.1 to 96.0\% for EATA** | yes |
| 247 | I152 |  | number | `to 96.2\% for EATA and from 16.9 to 83.3\% for SAR, where false adaptations fell from` | from 16.9 to 83.3\% for SAR | from 16.9 to 83.3\% for SAR | **from 13.6 to 83.5\% for SAR** | yes |
| 247 | I152 |  | number | `SAR, where false adaptations fell from 112 to 0.25 per 540 cells but regret rose. At` | from 112 to 0.25 per 540 | from 112 to 0.25 per 540 | **from 112 to 0.35 per 540** | yes |
| 247 | I153 |  | statement or constant of the design | `At severity 5 inclusion stayed below 80\% in every split for all three candidates.` | S |  |  | yes |
| 247 | I154 |  | statement | `Budgets from past labeled deployments also lose coverage on unseen types and severities` | S |  | statement | yes |

### mainsrc/sec9_limitations.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 7 | I155 |  | statement | `A single percentile of the development residuals of the same grid gave too small a budget in most tests and is` | S |  | statement | yes |
| 7 | I156 |  | statement | `The budget of Section~\ref{sec:frontier-limits} is built differently, from held-out corruption types, and rest` | S |  | statement | yes |
| 9 | I157 |  | statement | `: a larger radius lowers commitment but can raise regret wherever the frozen model happens to be the worse one` | S |  |  | yes |
| 9 | I158 |  | statement | `Changing the adapter, the checkpoint, the feature schema, or the update settings changes the prediction proble` | S |  |  | yes |
| 9 | I159 |  | design constant or statement | `\rev{the held-out comparisons of Sections~\ref{sec:calib-value} and~\ref{sec:transfer-map} show} what happens ` | S |  |  | yes |
| 23 | I160 |  | statement | `across the principal \del{empirical tracks} \rev{comparisons with fixed policies} is given in Supplementary Ta` | S |  |  | yes |

### supp/fig_e8.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 2 | I612 |  | Figure S2, Tent | `coordinates {(0.82,49.2) +- (0,15.8) -= (0,15.8) (1.82,49.7) +- (0,16.1) -= (0,16.4) (2.82,77.5) +- (0,8.1)` | (0.82,49.2) +- (0,15.8) -= (0,15.8) (1.82,49.7) +- (0,16.1) -= (0,16.4) (2.82,77.5) +- (0,8.1) -= (0,8.1) (3.82,33.1) +- (0,11.1) -= (0,11.1) (4.82,94.2) +- (0,3.6) -= (0,4.4) (5.82,60.6) +- (0,14.4) -= (0,14.7) | (0.82,49.2) +- (0,15.8) -= (0,15.8) (1.82,49.7) +- (0,16.1) -= (0,16.4) (2.82,77.5) +- (0,8.1) -= (0,8.1) (3.82,33.1) +- (0,11.1) -= (0,11.1) (4.82,94.2) +- (0,3.6) -= (0,4.4) (5.82,60.6) +- (0,14.4) -= (0,14.7) | **(0.82,48.3) +- (0,15.3) -= (0,15.6) (1.82,49.7) +- (0,16.4) -= (0,16.4) (2.82,84.4) +- (0,6.9) -= (0,7.5) (3.82,30.6) +- (0,11.9) -= (0,11.4) (4.82,95.3) +- (0,3.1) -= (0,3.6) (5.82,60.8) +- (0,14.4) -= (0,14.7)** | yes |
| 3 | I612 |  | Figure S2, EATA | `coordinates {(1.00,48.3) +- (0,15.6) -= (0,15.3) (2.00,49.2) +- (0,15.8) -= (0,16.7) (3.00,48.6) +- (0,16.4)` | (1.00,48.3) +- (0,15.6) -= (0,15.3) (2.00,49.2) +- (0,15.8) -= (0,16.7) (3.00,48.6) +- (0,16.4) -= (0,15.6) (4.00,28.1) +- (0,9.7) -= (0,9.4) (5.00,96.7) +- (0,1.9) -= (0,3.1) (6.00,55.3) +- (0,15.3) -= (0,15.6) | (1.00,48.3) +- (0,15.6) -= (0,15.3) (2.00,49.2) +- (0,15.8) -= (0,16.7) (3.00,48.6) +- (0,16.4) -= (0,15.6) (4.00,28.1) +- (0,9.7) -= (0,9.4) (5.00,96.7) +- (0,1.9) -= (0,3.1) (6.00,55.3) +- (0,15.3) -= (0,15.6) | **(1.00,49.2) +- (0,15.8) -= (0,16.1) (2.00,49.2) +- (0,16.1) -= (0,16.4) (3.00,50.3) +- (0,15.6) -= (0,14.7) (4.00,21.9) +- (0,10.0) -= (0,9.4) (5.00,93.6) +- (0,3.6) -= (0,5.0) (6.00,58.9) +- (0,14.7) -= (0,14.2)** | yes |
| 4 | I612 |  | Figure S2, SAR | `coordinates {(1.18,48.6) +- (0,15.8) -= (0,15.8) (2.18,50.0) +- (0,16.7) -= (0,16.7) (3.18,49.2) +- (0,16.4)` | (1.18,48.6) +- (0,15.8) -= (0,15.8) (2.18,50.0) +- (0,16.7) -= (0,16.7) (3.18,49.2) +- (0,16.4) -= (0,15.8) (4.18,26.7) +- (0,5.0) -= (0,4.7) (5.18,44.7) +- (0,14.2) -= (0,14.7) (6.18,83.9) +- (0,6.1) -= (0,6.4) | (1.18,48.6) +- (0,15.8) -= (0,15.8) (2.18,50.0) +- (0,16.7) -= (0,16.7) (3.18,49.2) +- (0,16.4) -= (0,15.8) (4.18,26.7) +- (0,5.0) -= (0,4.7) (5.18,44.7) +- (0,14.2) -= (0,14.7) (6.18,83.9) +- (0,6.1) -= (0,6.4) | **(1.18,48.6) +- (0,15.8) -= (0,15.8) (2.18,50.0) +- (0,16.7) -= (0,16.7) (3.18,49.2) +- (0,16.4) -= (0,15.8) (4.18,20.8) +- (0,5.6) -= (0,5.3) (5.18,41.4) +- (0,13.3) -= (0,13.6) (6.18,82.8) +- (0,6.4) -= (0,6.7)** | yes |

### supp/suppB.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 183 | I167 |  | FA_u of the two gates | `suffer high false-adaptation rates ($\FAu \approx 0.25$, committing harmful adaptation updates on 75\% of` | 0.25 | 0.25 | 0.25 | yes |
| 183 | I167 |  | share of harmful cells | `0.25$, committing harmful adaptation updates on 75\% of harmful cells). Uncalibrated point-benefit regression ` | 75\% | 75\% | 75\% | yes |
| 183 | I168 |  | regret | `Uncalibrated point-benefit regression achieves low regret (0.0004) but accepts a 4.1\% false adaptation rate` | 0.0004 | 0.0004 | 0.0004 | yes |
| 183 | I168 |  | false adaptation rate | `low regret (0.0004) but accepts a 4.1\% false adaptation rate ($\FAu = 0.0407$, deploying` | 4.1\% | 4.1\% | **4.2\%** | yes |
| 183 | I168 |  | FA_u | `4.1\% false adaptation rate ($\FAu = 0.0407$, deploying updates on 12.2\% of cells with` | 0.0407 | 0.0407 | **0.0417** | yes |
| 183 | I168 |  | of cells with B<=0 | `($\FAu = 0.0407$, deploying updates on 12.2\% of cells with $B \le 0$). In` | 12.2\% | 12.2\% | **12.5\%** | yes |
| 183 | I169 |  | FA_u | `on this evaluated panel ($\FAu = 0.0000$, 0\% harmful adaptation) with competitive regret (0.0018)` | 0.0000 | 0.0000 | 0.0000 | yes |
| 183 | I169 |  | regret | `0\% harmful adaptation) with competitive regret (0.0018) while executing 1,094 \ADAPT{} commitments on 1,439` | 0.0018 | 0.0018 | 0.0018 | yes |
| 183 | I169 |  | ADAPT | `with competitive regret (0.0018) while executing 1,094 \ADAPT{} commitments on 1,439 helpful cells (76.0\%` | 1,094 | 1,094 | 1,094 | yes |
| 183 | I169 |  | helpful cells | `while executing 1,094 \ADAPT{} commitments on 1,439 helpful cells (76.0\% cell capture). \rev{The zero` | 1,439 | 1,439 | **1,441** | yes |
| 183 | I169 |  | cell capture | `\ADAPT{} commitments on 1,439 helpful cells (76.0\% cell capture). \rev{The zero count holds for` | 76.0\% | 76.0\% | **75.9\%** | yes |
| 183 | I170 |  | number 1 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations for Tent (none in 71\% of them), 0 to 1 for` | 0 | 0 | 0 | yes |
| 183 | I170 |  | number 2 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations for Tent (none in 71\% of them), 0 to 1 for` | 3 | 3 | 3 | yes |
| 183 | I170 |  | number 3 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations for Tent (none in 71\% of them), 0 to 1 for` | 71 | 71 | 71 | yes |
| 183 | I170 |  | number 4 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations for Tent (none in 71\% of them), 0 to 1 for` | 0 | 0 | 0 | yes |
| 183 | I170 |  | number 5 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations for Tent (none in 71\% of them), 0 to 1 for` | 1 | 1 | **2** | yes |
| 183 | I170 |  | number 6 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations for Tent (none in 71\% of them), 0 to 1 for` | 92 | 92 | **66** | yes |
| 183 | I170 |  | number 7 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations for Tent (none in 71\% of them), 0 to 1 for` | 0 | 0 | 0 | yes |
| 183 | I170 |  | number 8 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations for Tent (none in 71\% of them), 0 to 1 for` | 1 | 1 | **2** | yes |
| 183 | I170 |  | number 9 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations for Tent (none in 71\% of them), 0 to 1 for` | 85 | 85 | **88** | yes |
| 183 | I171 |  | median-radius margin | `the other corruption types, which is 0.0242 throughout. It comes close to KGA but` | 0.0242 | 0.0242 | **0.0239** | yes |
| 183 | I172 |  | margin gate A/F/U | `not reproduce it: action counts are 1,090/328/742 against 1,094/334/732, and it makes one false` | 1,090/328/742 | 1,090/328/742 | **1,096/331/733** | yes |
| 183 | I172 |  | KGA A/F/U | `it: action counts are 1,090/328/742 against 1,094/334/732, and it makes one false \FREEZE{} ($\FFu` | 1,094/334/732 | 1,094/334/732 | **1,094/328/738** | yes |
| 183 | I172 |  | false FREEZE of the margin gate | `1,090/328/742 against 1,094/334/732, and it makes one false \FREEZE{} ($\FFu = 0.0005$) where KGA` | one | one | **two** | yes |
| 183 | I173 |  | FF_u of the margin gate | `makes one false \FREEZE{} ($\FFu = 0.0005$) where KGA makes none. Section~\ref{sec:add-margin} evaluates a` | 0.0005 | 0.0005 | **0.0009** | no |
| 183 | I173 |  | false FREEZE of KGA | `($\FFu = 0.0005$) where KGA makes none. Section~\ref{sec:add-margin} evaluates a genuine $\pm 0.02$ margin` | none | none | **one** | no |
| 187 | I174 |  | design constant or statement | `\caption{Systematic comparison of nine decision rules on the Protocol~B CIFAR-10-C Tent panel ($N = 2{,}160$ c` | S |  |  | yes |
| 187 | I175 |  | median-radius margin | `= 2{,}160$ for all rows. \rev{$^{\ddagger}$Margin 0.0242, the median KGA radius over the other` | 0.0242 | 0.0242 | **0.0239** | yes |
| 193 | I176 |  | mean score | `Always adapt & 0.7869 & 0.0080 & 2160 / 0 / 0 & 1.0000` | 0.7869 | 0.7869 | **0.7871** | yes |
| 193 | I176 |  | regret | `Always adapt & 0.7869 & 0.0080 & 2160 / 0 / 0 & 1.0000` | 0.0080 | 0.0080 | **0.0079** | yes |
| 193 | I176 |  | A / F / U | `0.7869 & 0.0080 & 2160 / 0 / 0 & 1.0000 & 0.0000 \\` | 2160 / 0 / 0 | 2160 / 0 / 0 | 2160 / 0 / 0 | yes |
| 193 | I176 |  | commitment | `0.7869 & 0.0080 & 2160 / 0 / 0 & 1.0000 & 0.0000 \\` | 1.0000 | 1.0000 | 1.0000 | yes |
| 193 | I176 |  | abstention | `0.7869 & 0.0080 & 2160 / 0 / 0 & 1.0000 & 0.0000 \\` | 0.0000 | 0.0000 | 0.0000 | yes |
| 194 | I177 |  | mean score | `Always freeze & 0.6709 & 0.1239 & 0 / 2160 / 0 & 1.0000` | 0.6709 | 0.6709 | 0.6709 | yes |
| 194 | I177 |  | regret | `Always freeze & 0.6709 & 0.1239 & 0 / 2160 / 0 & 1.0000` | 0.1239 | 0.1239 | **0.1241** | yes |
| 194 | I177 |  | A / F / U | `freeze & 0.6709 & 0.1239 & 0 / 2160 / 0 & 1.0000 & 0.0000 \\` | 0 / 2160 / 0 | 0 / 2160 / 0 | 0 / 2160 / 0 | yes |
| 194 | I177 |  | commitment | `freeze & 0.6709 & 0.1239 & 0 / 2160 / 0 & 1.0000 & 0.0000 \\` | 1.0000 | 1.0000 | 1.0000 | yes |
| 194 | I177 |  | abstention | `freeze & 0.6709 & 0.1239 & 0 / 2160 / 0 & 1.0000 & 0.0000 \\` | 0.0000 | 0.0000 | 0.0000 | yes |
| 195 | I178 |  | mean score | `Confidence gate & 0.7869 & 0.0080 & 1834 / 326 / 0 & 1.0000` | 0.7869 | 0.7869 | **0.7871** | yes |
| 195 | I178 |  | regret | `Confidence gate & 0.7869 & 0.0080 & 1834 / 326 / 0 & 1.0000` | 0.0080 | 0.0080 | **0.0079** | yes |
| 195 | I178 |  | A / F / U | `0.7869 & 0.0080 & 1834 / 326 / 0 & 1.0000 & 0.0000 \\` | 1834 / 326 / 0 | 1834 / 326 / 0 | **1833 / 327 / 0** | yes |
| 195 | I178 |  | commitment | `0.7869 & 0.0080 & 1834 / 326 / 0 & 1.0000 & 0.0000 \\` | 1.0000 | 1.0000 | 1.0000 | yes |
| 195 | I178 |  | abstention | `0.7869 & 0.0080 & 1834 / 326 / 0 & 1.0000 & 0.0000 \\` | 0.0000 | 0.0000 | 0.0000 | yes |
| 196 | I179 |  | mean score | `Entropy gate & 0.7868 & 0.0081 & 1812 / 348 / 0 & 1.0000` | 0.7868 | 0.7868 | **0.7870** | yes |
| 196 | I179 |  | regret | `Entropy gate & 0.7868 & 0.0081 & 1812 / 348 / 0 & 1.0000` | 0.0081 | 0.0081 | 0.0081 | yes |
| 196 | I179 |  | A / F / U | `0.7868 & 0.0081 & 1812 / 348 / 0 & 1.0000 & 0.0000 \\` | 1812 / 348 / 0 | 1812 / 348 / 0 | 1812 / 348 / 0 | yes |
| 196 | I179 |  | commitment | `0.7868 & 0.0081 & 1812 / 348 / 0 & 1.0000 & 0.0000 \\` | 1.0000 | 1.0000 | 1.0000 | yes |
| 196 | I179 |  | abstention | `0.7868 & 0.0081 & 1812 / 348 / 0 & 1.0000 & 0.0000 \\` | 0.0000 | 0.0000 | 0.0000 | yes |
| 197 | I180 |  | mean score | `Drift/KL gate & 0.6709 & 0.1239 & 0 / 2160 / 0 & 1.0000` | 0.6709 | 0.6709 | 0.6709 | yes |
| 197 | I180 |  | regret | `Drift/KL gate & 0.6709 & 0.1239 & 0 / 2160 / 0 & 1.0000` | 0.1239 | 0.1239 | **0.1241** | yes |
| 197 | I180 |  | A / F / U | `gate & 0.6709 & 0.1239 & 0 / 2160 / 0 & 1.0000 & 0.0000 \\` | 0 / 2160 / 0 | 0 / 2160 / 0 | 0 / 2160 / 0 | yes |
| 197 | I180 |  | commitment | `gate & 0.6709 & 0.1239 & 0 / 2160 / 0 & 1.0000 & 0.0000 \\` | 1.0000 | 1.0000 | 1.0000 | yes |
| 197 | I180 |  | abstention | `gate & 0.6709 & 0.1239 & 0 / 2160 / 0 & 1.0000 & 0.0000 \\` | 0.0000 | 0.0000 | 0.0000 | yes |
| 198 | I181 |  | mean score | `ATC-style estimator & 0.7914 & 0.0035 & 1467 / 693 / 0 & 1.0000` | 0.7914 | 0.7914 | **0.7912** | yes |
| 198 | I181 |  | regret | `ATC-style estimator & 0.7914 & 0.0035 & 1467 / 693 / 0 & 1.0000` | 0.0035 | 0.0035 | **0.0039** | yes |
| 198 | I181 |  | A / F / U | `0.7914 & 0.0035 & 1467 / 693 / 0 & 1.0000 & 0.0000 \\` | 1467 / 693 / 0 | 1467 / 693 / 0 | **1445 / 715 / 0** | yes |
| 198 | I181 |  | commitment | `0.7914 & 0.0035 & 1467 / 693 / 0 & 1.0000 & 0.0000 \\` | 1.0000 | 1.0000 | 1.0000 | yes |
| 198 | I181 |  | abstention | `0.7914 & 0.0035 & 1467 / 693 / 0 & 1.0000 & 0.0000 \\` | 0.0000 | 0.0000 | 0.0000 | yes |
| 199 | I182 |  | mean score | `Point-benefit gate & 0.7945 & 0.0004 & 1471 / 689 / 0 & 1.0000` | 0.7945 | 0.7945 | **0.7946** | yes |
| 199 | I182 |  | regret | `Point-benefit gate & 0.7945 & 0.0004 & 1471 / 689 / 0 & 1.0000` | 0.0004 | 0.0004 | 0.0004 | yes |
| 199 | I182 |  | A / F / U | `0.7945 & 0.0004 & 1471 / 689 / 0 & 1.0000 & 0.0000 \\` | 1471 / 689 / 0 | 1471 / 689 / 0 | **1467 / 693 / 0** | yes |
| 199 | I182 |  | commitment | `0.7945 & 0.0004 & 1471 / 689 / 0 & 1.0000 & 0.0000 \\` | 1.0000 | 1.0000 | 1.0000 | yes |
| 199 | I182 |  | abstention | `0.7945 & 0.0004 & 1471 / 689 / 0 & 1.0000 & 0.0000 \\` | 0.0000 | 0.0000 | 0.0000 | yes |
| 200 | I183 |  | mean score | `\rev{Median-radius margin gate$^{\ddagger}$} & 0.7930 & 0.0018 & 1090 / 328 / 742 &` | 0.7930 | 0.7930 | **0.7932** | yes |
| 200 | I183 |  | regret | `\rev{Median-radius margin gate$^{\ddagger}$} & 0.7930 & 0.0018 & 1090 / 328 / 742 &` | 0.0018 | 0.0018 | 0.0018 | yes |
| 200 | I183 |  | A / F / U | `0.7930 & 0.0018 & 1090 / 328 / 742 & 0.6565 & 0.3435 \\` | 1090 / 328 / 742 | 1090 / 328 / 742 | **1096 / 331 / 733** | yes |
| 200 | I183 |  | commitment | `0.7930 & 0.0018 & 1090 / 328 / 742 & 0.6565 & 0.3435 \\` | 0.6565 | 0.6565 | **0.6606** | yes |
| 200 | I183 |  | abstention | `0.7930 & 0.0018 & 1090 / 328 / 742 & 0.6565 & 0.3435 \\` | 0.3435 | 0.3435 | **0.3394** | yes |
| 201 | I184 |  | mean score | `KGA calibrated interval gate & 0.7931 & 0.0018 & 1094 / 334 / 732` | 0.7931 | 0.7931 | **0.7932** | yes |
| 201 | I184 |  | regret | `calibrated interval gate & 0.7931 & 0.0018 & 1094 / 334 / 732 &` | 0.0018 | 0.0018 | 0.0018 | yes |
| 201 | I184 |  | A / F / U | `0.7931 & 0.0018 & 1094 / 334 / 732 & 0.6611 & 0.3389 \\` | 1094 / 334 / 732 | 1094 / 334 / 732 | **1094 / 328 / 738** | yes |
| 201 | I184 |  | commitment | `0.7931 & 0.0018 & 1094 / 334 / 732 & 0.6611 & 0.3389 \\` | 0.6611 | 0.6611 | **0.6583** | yes |
| 201 | I184 |  | abstention | `0.7931 & 0.0018 & 1094 / 334 / 732 & 0.6611 & 0.3389 \\` | 0.3389 | 0.3389 | **0.3417** | yes |
| 208 | I185 |  | design constant or statement | `\caption{Systematic comparison of nine decision rules: directional errors and benefit capture (same $N = 2{,}1` | S |  |  | yes |
| 208 | I186 |  | N(B<=0) | `0$ cells ($N_{B \le 0} = 721$; $N_{B<0} = 714$, $N_{B=0} = 7$) that` | 721 | 721 | **719** | yes |
| 208 | I186 |  | N(B<0) | `\le 0} = 721$; $N_{B<0} = 714$, $N_{B=0} = 7$) that received \ADAPT, satisfying` | 714 | 714 | **712** | yes |
| 208 | I186 |  | N(B=0) | `721$; $N_{B<0} = 714$, $N_{B=0} = 7$) that received \ADAPT, satisfying $\FAu \times N` | 7 | 7 | 7 | yes |
| 208 | I186 |  | N(B<=0), repeated | `\times N = \text{Nonpos.\ adapt} \times 721$. Positive benefit captured is the fraction of` | 721 | 721 | **719** | yes |
| 208 | I187 |  | ADAPT | `- \text{captured}$. KGA executed \ADAPT{} on 1,094 of 1,439 helpful cells (76.0\% cell capture),` | 1,094 | 1,094 | 1,094 | yes |
| 208 | I187 |  | helpful cells | `KGA executed \ADAPT{} on 1,094 of 1,439 helpful cells (76.0\% cell capture), abstaining on` | 1,439 | 1,439 | **1,441** | yes |
| 208 | I187 |  | cell capture | `on 1,094 of 1,439 helpful cells (76.0\% cell capture), abstaining on the remainder where` | 76.0\% | 76.0\% | **75.9\%** | yes |
| 208 | I188 |  | FA_u | `intervals overlap zero; zero nonpositive cells received \ADAPT{} ($\FAu = 0.0000$). \rev{$^{\ddagger}$As in Ta` | 0.0000 | 0.0000 | 0.0000 | yes |
| 214 | I189 |  | FA_u | `Always adapt & 0.3338 & 0.3338 & 0.0000 & -- & 1.0000 & 1.0000` | 0.3338 | 0.3338 | **0.3329** | yes |
| 214 | I189 |  | FA_c | `Always adapt & 0.3338 & 0.3338 & 0.0000 & -- & 1.0000 & 1.0000` | 0.3338 | 0.3338 | **0.3329** | yes |
| 214 | I189 |  | FF_u | `adapt & 0.3338 & 0.3338 & 0.0000 & -- & 1.0000 & 1.0000 &` | 0.0000 | 0.0000 | 0.0000 | yes |
| 214 | I189 |  | FF_c | `0.3338 & 0.3338 & 0.0000 & -- & 1.0000 & 1.0000 & 0.0000 \\` | -- | -- | -- | yes |
| 214 | I189 |  | nonpos. adapt | `0.3338 & 0.3338 & 0.0000 & -- & 1.0000 & 1.0000 & 0.0000 \\` | 1.0000 | 1.0000 | 1.0000 | yes |
| 214 | I189 |  | captured | `0.3338 & 0.3338 & 0.0000 & -- & 1.0000 & 1.0000 & 0.0000 \\` | 1.0000 | 1.0000 | 1.0000 | yes |
| 214 | I189 |  | forgone | `0.3338 & 0.3338 & 0.0000 & -- & 1.0000 & 1.0000 & 0.0000 \\` | 0.0000 | 0.0000 | 0.0000 | yes |
| 215 | I190 |  | FA_u | `Always freeze & 0.0000 & -- & 0.6694 & 0.6694 & 0.0000 & 0.0000` | 0.0000 | 0.0000 | 0.0000 | yes |
| 215 | I190 |  | FA_c | `Always freeze & 0.0000 & -- & 0.6694 & 0.6694 & 0.0000 & 0.0000` | -- | -- | -- | yes |
| 215 | I190 |  | FF_u | `freeze & 0.0000 & -- & 0.6694 & 0.6694 & 0.0000 & 0.0000 &` | 0.6694 | 0.6694 | **0.6704** | yes |
| 215 | I190 |  | FF_c | `freeze & 0.0000 & -- & 0.6694 & 0.6694 & 0.0000 & 0.0000 & 1.0000 \\` | 0.6694 | 0.6694 | **0.6704** | yes |
| 215 | I190 |  | nonpos. adapt | `freeze & 0.0000 & -- & 0.6694 & 0.6694 & 0.0000 & 0.0000 & 1.0000 \\` | 0.0000 | 0.0000 | 0.0000 | yes |
| 215 | I190 |  | captured | `freeze & 0.0000 & -- & 0.6694 & 0.6694 & 0.0000 & 0.0000 & 1.0000 \\` | 0.0000 | 0.0000 | 0.0000 | yes |
| 215 | I190 |  | forgone | `freeze & 0.0000 & -- & 0.6694 & 0.6694 & 0.0000 & 0.0000 & 1.0000 \\` | 1.0000 | 1.0000 | 1.0000 | yes |
| 216 | I191 |  | FA_u | `Confidence gate & 0.2505 & 0.2950 & 0.0699 & 0.4632 & 0.7503 & 0.9958` | 0.2505 | 0.2505 | **0.2500** | yes |
| 216 | I191 |  | FA_c | `Confidence gate & 0.2505 & 0.2950 & 0.0699 & 0.4632 & 0.7503 & 0.9958` | 0.2950 | 0.2950 | **0.2946** | yes |
| 216 | I191 |  | FF_u | `gate & 0.2505 & 0.2950 & 0.0699 & 0.4632 & 0.7503 & 0.9958 &` | 0.0699 | 0.0699 | **0.0708** | yes |
| 216 | I191 |  | FF_c | `0.2505 & 0.2950 & 0.0699 & 0.4632 & 0.7503 & 0.9958 & 0.0042 \\` | 0.4632 | 0.4632 | **0.4679** | yes |
| 216 | I191 |  | nonpos. adapt | `0.2505 & 0.2950 & 0.0699 & 0.4632 & 0.7503 & 0.9958 & 0.0042 \\` | 0.7503 | 0.7503 | **0.7510** | yes |
| 216 | I191 |  | captured | `0.2505 & 0.2950 & 0.0699 & 0.4632 & 0.7503 & 0.9958 & 0.0042 \\` | 0.9958 | 0.9958 | **0.9957** | yes |
| 216 | I191 |  | forgone | `0.2505 & 0.2950 & 0.0699 & 0.4632 & 0.7503 & 0.9958 & 0.0042 \\` | 0.0042 | 0.0042 | **0.0043** | yes |
| 217 | I192 |  | FA_u | `Entropy gate & 0.2486 & 0.2964 & 0.0782 & 0.4856 & 0.7448 & 0.9948` | 0.2486 | 0.2486 | **0.2481** | yes |
| 217 | I192 |  | FA_c | `Entropy gate & 0.2486 & 0.2964 & 0.0782 & 0.4856 & 0.7448 & 0.9948` | 0.2964 | 0.2964 | **0.2958** | yes |
| 217 | I192 |  | FF_u | `gate & 0.2486 & 0.2964 & 0.0782 & 0.4856 & 0.7448 & 0.9948 &` | 0.0782 | 0.0782 | **0.0787** | yes |
| 217 | I192 |  | FF_c | `0.2486 & 0.2964 & 0.0782 & 0.4856 & 0.7448 & 0.9948 & 0.0052 \\` | 0.4856 | 0.4856 | **0.4885** | yes |
| 217 | I192 |  | nonpos. adapt | `0.2486 & 0.2964 & 0.0782 & 0.4856 & 0.7448 & 0.9948 & 0.0052 \\` | 0.7448 | 0.7448 | **0.7455** | yes |
| 217 | I192 |  | captured | `0.2486 & 0.2964 & 0.0782 & 0.4856 & 0.7448 & 0.9948 & 0.0052 \\` | 0.9948 | 0.9948 | 0.9948 | yes |
| 217 | I192 |  | forgone | `0.2486 & 0.2964 & 0.0782 & 0.4856 & 0.7448 & 0.9948 & 0.0052 \\` | 0.0052 | 0.0052 | 0.0052 | yes |
| 218 | I193 |  | FA_u | `Drift/KL gate & 0.0000 & -- & 0.6694 & 0.6694 & 0.0000 & 0.0000` | 0.0000 | 0.0000 | 0.0000 | yes |
| 218 | I193 |  | FA_c | `Drift/KL gate & 0.0000 & -- & 0.6694 & 0.6694 & 0.0000 & 0.0000` | -- | -- | -- | yes |
| 218 | I193 |  | FF_u | `gate & 0.0000 & -- & 0.6694 & 0.6694 & 0.0000 & 0.0000 &` | 0.6694 | 0.6694 | **0.6704** | yes |
| 218 | I193 |  | FF_c | `gate & 0.0000 & -- & 0.6694 & 0.6694 & 0.0000 & 0.0000 & 1.0000 \\` | 0.6694 | 0.6694 | **0.6704** | yes |
| 218 | I193 |  | nonpos. adapt | `gate & 0.0000 & -- & 0.6694 & 0.6694 & 0.0000 & 0.0000 & 1.0000 \\` | 0.0000 | 0.0000 | 0.0000 | yes |
| 218 | I193 |  | captured | `gate & 0.0000 & -- & 0.6694 & 0.6694 & 0.0000 & 0.0000 & 1.0000 \\` | 0.0000 | 0.0000 | 0.0000 | yes |
| 218 | I193 |  | forgone | `gate & 0.0000 & -- & 0.6694 & 0.6694 & 0.0000 & 0.0000 & 1.0000 \\` | 1.0000 | 1.0000 | 1.0000 | yes |
| 219 | I194 |  | FA_u | `ATC-style estimator & 0.1111 & 0.1636 & 0.1009 & 0.3146 & 0.3329 & 0.9926` | 0.1111 | 0.1111 | **0.1102** | yes |
| 219 | I194 |  | FA_c | `ATC-style estimator & 0.1111 & 0.1636 & 0.1009 & 0.3146 & 0.3329 & 0.9926` | 0.1636 | 0.1636 | **0.1647** | yes |
| 219 | I194 |  | FF_u | `estimator & 0.1111 & 0.1636 & 0.1009 & 0.3146 & 0.3329 & 0.9926 &` | 0.1009 | 0.1009 | **0.1111** | yes |
| 219 | I194 |  | FF_c | `0.1111 & 0.1636 & 0.1009 & 0.3146 & 0.3329 & 0.9926 & 0.0074 \\` | 0.3146 | 0.3146 | **0.3357** | yes |
| 219 | I194 |  | nonpos. adapt | `0.1111 & 0.1636 & 0.1009 & 0.3146 & 0.3329 & 0.9926 & 0.0074 \\` | 0.3329 | 0.3329 | **0.3310** | yes |
| 219 | I194 |  | captured | `0.1111 & 0.1636 & 0.1009 & 0.3146 & 0.3329 & 0.9926 & 0.0074 \\` | 0.9926 | 0.9926 | **0.9892** | yes |
| 219 | I194 |  | forgone | `0.1111 & 0.1636 & 0.1009 & 0.3146 & 0.3329 & 0.9926 & 0.0074 \\` | 0.0074 | 0.0074 | **0.0108** | yes |
| 220 | I195 |  | FA_u | `Point-benefit gate & 0.0407 & 0.0598 & 0.0273 & 0.0856 & 0.1221 & 0.9989` | 0.0407 | 0.0407 | **0.0417** | yes |
| 220 | I195 |  | FA_c | `Point-benefit gate & 0.0407 & 0.0598 & 0.0273 & 0.0856 & 0.1221 & 0.9989` | 0.0598 | 0.0598 | **0.0613** | yes |
| 220 | I195 |  | FF_u | `gate & 0.0407 & 0.0598 & 0.0273 & 0.0856 & 0.1221 & 0.9989 &` | 0.0273 | 0.0273 | **0.0310** | yes |
| 220 | I195 |  | FF_c | `0.0407 & 0.0598 & 0.0273 & 0.0856 & 0.1221 & 0.9989 & 0.0011 \\` | 0.0856 | 0.0856 | **0.0967** | yes |
| 220 | I195 |  | nonpos. adapt | `0.0407 & 0.0598 & 0.0273 & 0.0856 & 0.1221 & 0.9989 & 0.0011 \\` | 0.1221 | 0.1221 | **0.1252** | yes |
| 220 | I195 |  | captured | `0.0407 & 0.0598 & 0.0273 & 0.0856 & 0.1221 & 0.9989 & 0.0011 \\` | 0.9989 | 0.9989 | 0.9989 | yes |
| 220 | I195 |  | forgone | `0.0407 & 0.0598 & 0.0273 & 0.0856 & 0.1221 & 0.9989 & 0.0011 \\` | 0.0011 | 0.0011 | 0.0011 | yes |
| 221 | I196 |  | FA_u | `\rev{Median-radius margin gate$^{\ddagger}$} & 0.0000 & 0.0000 & 0.0005 & 0.0030 & 0.0000 &` | 0.0000 | 0.0000 | 0.0000 | yes |
| 221 | I196 |  | FA_c | `\rev{Median-radius margin gate$^{\ddagger}$} & 0.0000 & 0.0000 & 0.0005 & 0.0030 & 0.0000 &` | 0.0000 | 0.0000 | 0.0000 | yes |
| 221 | I196 |  | FF_u | `gate$^{\ddagger}$} & 0.0000 & 0.0000 & 0.0005 & 0.0030 & 0.0000 & 0.9851 &` | 0.0005 | 0.0005 | **0.0009** | yes |
| 221 | I196 |  | FF_c | `0.0000 & 0.0000 & 0.0005 & 0.0030 & 0.0000 & 0.9851 & 0.0149 \\` | 0.0030 | 0.0030 | **0.0060** | yes |
| 221 | I196 |  | nonpos. adapt | `0.0000 & 0.0000 & 0.0005 & 0.0030 & 0.0000 & 0.9851 & 0.0149 \\` | 0.0000 | 0.0000 | 0.0000 | yes |
| 221 | I196 |  | captured | `0.0000 & 0.0000 & 0.0005 & 0.0030 & 0.0000 & 0.9851 & 0.0149 \\` | 0.9851 | 0.9851 | **0.9856** | yes |
| 221 | I196 |  | forgone | `0.0000 & 0.0000 & 0.0005 & 0.0030 & 0.0000 & 0.9851 & 0.0149 \\` | 0.0149 | 0.0149 | **0.0144** | yes |
| 222 | I197 |  | FA_u | `KGA calibrated interval gate & 0.0000 & 0.0000 & 0.0000 & 0.0000 & 0.0000` | 0.0000 | 0.0000 | 0.0000 | yes |
| 222 | I197 |  | FA_c | `calibrated interval gate & 0.0000 & 0.0000 & 0.0000 & 0.0000 & 0.0000 &` | 0.0000 | 0.0000 | 0.0000 | yes |
| 222 | I197 |  | FF_u | `gate & 0.0000 & 0.0000 & 0.0000 & 0.0000 & 0.0000 & 0.9855 &` | 0.0000 | 0.0000 | **0.0005** | yes |
| 222 | I197 |  | FF_c | `0.0000 & 0.0000 & 0.0000 & 0.0000 & 0.0000 & 0.9855 & 0.0145 \\` | 0.0000 | 0.0000 | **0.0030** | yes |
| 222 | I197 |  | nonpos. adapt | `0.0000 & 0.0000 & 0.0000 & 0.0000 & 0.0000 & 0.9855 & 0.0145 \\` | 0.0000 | 0.0000 | 0.0000 | yes |
| 222 | I197 |  | captured | `0.0000 & 0.0000 & 0.0000 & 0.0000 & 0.0000 & 0.9855 & 0.0145 \\` | 0.9855 | 0.9855 | **0.9854** | yes |
| 222 | I197 |  | forgone | `0.0000 & 0.0000 & 0.0000 & 0.0000 & 0.0000 & 0.9855 & 0.0145 \\` | 0.0145 | 0.0145 | **0.0146** | yes |
| 397 | I198 |  | statement | `\rev{It compares KGA with two project-written scalar rules, an entropy-based and a confidence-based rule in th` | S |  |  | yes |
| 397 | I199 |  | KGA, prior policy | `the Tent primary panel: KGA $= 0.0016$, ``AETTA-style'' rule $= 0.0073$, ``POEM-style'' rule $=` | 0.0016 | 0.0016 | 0.0016 | no |
| 397 | I199 |  | AETTA-style | `KGA $= 0.0016$, ``AETTA-style'' rule $= 0.0073$, ``POEM-style'' rule $= 0.0088$, always-adapt $= 0.0080$,` | 0.0073 | 0.0074* | 0.0073 | no |
| 397 | I199 |  | POEM-style | `rule $= 0.0073$, ``POEM-style'' rule $= 0.0088$, always-adapt $= 0.0080$, always-freeze $= 0.1238$. Scoring` | 0.0088 | 0.0088 | 0.0088 | no |
| 397 | I199 |  | always-adapt | ```POEM-style'' rule $= 0.0088$, always-adapt $= 0.0080$, always-freeze $= 0.1238$. Scoring the saved decisions` | 0.0080 | 0.0080 | **0.0079** | no |
| 397 | I199 |  | always-freeze | `0.0088$, always-adapt $= 0.0080$, always-freeze $= 0.1238$. Scoring the saved decisions of the two` | 0.1238 | 0.1239* | **0.1241** | no |
| 397 | I200 |  | POEM-style: regret (FA_u) | `gives mean regrets of 0.0088 for the ``POEM-style'' rule ($\FAu = 0.2468$), 0.0074 for the ``AETTA-style'' rul` | 0.0088 (0.2468) | 0.0088 (0.2468) | **0.0088 (0.2463)** | no |
| 397 | I200 |  | AETTA-style: regret (FA_u) | `0.0074 for the ``AETTA-style'' rule ($\FAu = 0.2417$), and 0.0018 for KGA` | 0.0074 (0.2417) | 0.0074 (0.2417) | **0.0073 (0.2412)** | no |
| 397 | I200 |  | KGA: regret (FA_u), commitment | `and 0.0018 for KGA ($\FAu = 0.0000$ in the reported fold assignment, 66.1\% commitment)` | 0.0018 (0.0000), 66.1% | 0.0018 (0.0000), 66.1% | **0.0018 (0.0000), 65.8%** | yes |
| 397 | I201 |  | Tent gap, POEM-style | `the gaps for Tent are $+0.706$ percentage points for the ``POEM-style'' rule` | +0.706 [0.488, 0.896] | +0.706 [0.488, 0.896] | **+0.699 [0.477, 0.891]** | yes |
| 397 | I201 |  | Tent gap, AETTA-style | `and $+0.559$ for the ``AETTA-style'' rule ($[0.222, 0.817]$)` | +0.559 [0.222, 0.817] | +0.559 [0.222, 0.817] | **+0.552 [0.209, 0.812]** | yes |
| 397 | I202 |  | EATA gap, POEM-style | `For EATA they are $+0.224$ ($[0.035, 0.390]$) and $+0.074$ ($[-0.088, 0.201]$); the second interval includes z` | +0.224 [0.035, 0.390] | +0.224 [0.035, 0.390] | **+0.213 [0.010, 0.382]** | yes |
| 397 | I202 |  | EATA gap, AETTA-style | `For EATA they are $+0.224$ ($[0.035, 0.390]$) and $+0.074$ ($[-0.088, 0.201]$); the second interval includes z` | +0.074 [-0.088, 0.201] | +0.074 [-0.088, 0.201] | **+0.065 [-0.115, 0.204]** | yes |
| 417 | I203 |  | earlier draft, three ranges | `The ranges reported in that draft (1.4--50$\times$ undersizing, 24--73\% proxy interval violations, and 0.4--1` | S |  | not computed (historical) | yes |
| 417 | I203 |  | undersizing factor | `were reproduced on its panel; on the current panel they are 1.3--6.5$\times$, 26--68\% and 0.1--16.5\%` | 1.3--6.5 | 1.3--6.5 | **1.3--6.6** | yes |
| 417 | I203 |  | interval violations (%) | `were reproduced on its panel; on the current panel they are 1.3--6.5$\times$, 26--68\% and 0.1--16.5\%` | 26--68 | 26--68 | 26--68 | yes |
| 417 | I203 |  | decision errors (%) | `were reproduced on its panel; on the current panel they are 1.3--6.5$\times$, 26--68\% and 0.1--16.5\%` | 0.1--16.5 | 0.1--16.5 | **0.3--16.6** | yes |
| 417 | I204 |  | statement | `also declares a benefit-scale budget from development cells, but as the largest of five percentiles, each from` | S |  | statement | yes |
| 417 | I205 |  | cells inside the budget (%) | `it covered the residual on 93--97\% of cells.} A credible budget $\beta$ must come` | 93--97 | 93--97 | 93--97 | yes |

### supp/suppC_F.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 17 | I206 |  | statement | `CIFAR-10-C Tent regret (empirical) & \leavevmode\rev{Table~6} and Table~\ref{tab:family-sens}; frozen Tent con` | S |  |  | yes |
| 18 | I207 |  | statement | `CIFAR-10-C EATA regret (empirical) & \leavevmode\rev{Table~6} and Table~\ref{tab:family-sens}; frozen EATA con` | S |  |  | yes |
| 37 | I208 |  | ADAPT per candidate | `\leavevmode\rev{CIFAR-10-C: 475--542 \ADAPT{} per candidate, none wrong, on 22--25\% of cells; ImageNet-C: 8, ` | 475--542 | 475--542 | **475--539** | yes |
| 37 | I208 |  | cells committed (%) | `none wrong, on 22--25\% of cells; ImageNet-C: 8, 6 and 15 commitments in 135` | 22--25 | 22--25 | 22--25 | yes |
| 38 | I209 |  | number 1 of 2 in the sentence | `under the stricter split of Table~11), 50.5--60.7\% on corruption types (88.1--91.7\% with the radius from hel` | 50.5--60.7 | 50.5--60.7 | **48.8--61.5** | yes |
| 38 | I209 |  | number 2 of 2 in the sentence | `under the stricter split of Table~11), 50.5--60.7\% on corruption types (88.1--91.7\% with the radius from hel` | 88.1--91.7 | 88.1--91.7 | **87.9--91.7** | yes |
| 38 | I210 |  | number | `(88.1--91.7\% with the radius from held-out types), 10.5--51.6\% on severities, 79.0\% on Office-Home domains,` | 10.5--51.6\% on severities | 10.5--51.6\% on severities | **9.0--51.7\% on severities** | yes |
| 39 | I211 |  | statement | `\leavevmode\rev{near nominal on random CIFAR-10-C splits; not on unseen types or severities}` | S |  | statement | yes |
| 40 | I212 |  | opposite-sign pairs on CIFAR-10-C | `\leavevmode\rev{three ImageNet-C condition pairs, none on CIFAR-10-C; not equality of evidence laws}` | 0 | 0 | 0 | yes |
| 67 | I213 |  | statement | `\rev{All grid counts in Table~\ref{tab:exposure} are for the reported assignment of cells to folds.` | S |  |  | yes |
| 67 | I214 |  | number 1 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations for CIFAR-10-C Tent (none in 71\% of them),` | 0 | 0 | 0 | yes |
| 67 | I214 |  | number 2 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations for CIFAR-10-C Tent (none in 71\% of them),` | 3 | 3 | 3 | yes |
| 67 | I214 |  | number 3 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations for CIFAR-10-C Tent (none in 71\% of them),` | 71 | 71 | 71 | yes |
| 67 | I214 |  | number 4 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations for CIFAR-10-C Tent (none in 71\% of them),` | 0 | 0 | 0 | yes |
| 67 | I214 |  | number 5 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations for CIFAR-10-C Tent (none in 71\% of them),` | 1 | 1 | **2** | yes |
| 67 | I214 |  | number 6 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations for CIFAR-10-C Tent (none in 71\% of them),` | 92 | 92 | **66** | yes |
| 67 | I214 |  | number 7 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations for CIFAR-10-C Tent (none in 71\% of them),` | 0 | 0 | 0 | yes |
| 67 | I214 |  | number 8 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations for CIFAR-10-C Tent (none in 71\% of them),` | 1 | 1 | **2** | yes |
| 67 | I214 |  | number 9 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations for CIFAR-10-C Tent (none in 71\% of them),` | 85 | 85 | **88** | yes |
| 73 | I215 |  | Tent A/F/U | `\rev{Table~6} of the main text), yielding 1,094/334/732 for CIFAR-10-C Tent ($\FAu = 0.0000$), 1,207/118/835` | 1,094/334/732 | 1,094/334/732 | **1,094/328/738** | yes |
| 73 | I215 |  | Tent FA_u | `1,094/334/732 for CIFAR-10-C Tent ($\FAu = 0.0000$), 1,207/118/835 for EATA ($\FAu = 0.0000$), and` | 0.0000 | 0.0000 | 0.0000 | yes |
| 73 | I215 |  | EATA A/F/U | `for CIFAR-10-C Tent ($\FAu = 0.0000$), 1,207/118/835 for EATA ($\FAu = 0.0000$), and 1,430/0/730` | 1,207/118/835 | 1,207/118/835 | **1,199/107/854** | yes |
| 73 | I215 |  | EATA FA_u | `0.0000$), 1,207/118/835 for EATA ($\FAu = 0.0000$), and 1,430/0/730 for SAR ($\FAu = 0.0005$).` | 0.0000 | 0.0000 | 0.0000 | yes |
| 73 | I215 |  | SAR A/F/U | `for EATA ($\FAu = 0.0000$), and 1,430/0/730 for SAR ($\FAu = 0.0005$). The earlier` | 1,430/0/730 | 1,430/0/730 | **1,432/0/728** | yes |
| 73 | I215 |  | SAR FA_u | `and 1,430/0/730 for SAR ($\FAu = 0.0005$). The earlier historical LOO diagnostic replay (Protocol~A` | 0.0005 | 0.0005 | 0.0005 | yes |
| 73 | I216 |  | Tent leave-one-out A/F/U | `statistics on archived $\hat b$) yielded 1,107/359/694 for Tent, 1,241/132/787 for EATA, and 1,446/0/714` | 1,107/359/694 | 1,107/359/694 | **1,111/363/686** | no |
| 73 | I216 |  | EATA leave-one-out A/F/U | `$\hat b$) yielded 1,107/359/694 for Tent, 1,241/132/787 for EATA, and 1,446/0/714 for SAR (all` | 1,241/132/787 | 1,241/132/787 | **1,237/121/802** | no |
| 73 | I216 |  | SAR leave-one-out A/F/U | `for Tent, 1,241/132/787 for EATA, and 1,446/0/714 for SAR (all with $\FAu = 0.0000$).` | 1,446/0/714 | 1,446/0/714 | **1,448/0/712** | no |
| 73 | I216 |  | FA_u, all three | `for SAR (all with $\FAu = 0.0000$). Harm and false adaptation are defined by` | 0.0000 | 0.0000 | 0.0000 | no |
| 73 | I217 |  | statement | `\rev{Evaluations with the scored unit held out from calibration are in Tables~\ref{tab:add-family}, \ref{tab:a` | S |  |  | yes |
| 85 | I218 |  | A | `CIFAR--10--C Tent & 2160 & 1094 & 334 & 732 & 0 & .0000` | 1094 | 1094 | 1094 | yes |
| 85 | I218 |  | F | `Tent & 2160 & 1094 & 334 & 732 & 0 & .0000 &` | 334 | 334 | **328** | yes |
| 85 | I218 |  | U | `2160 & 1094 & 334 & 732 & 0 & .0000 & 5 seeds` | 732 | 732 | **738** | yes |
| 85 | I218 |  | false A | `1094 & 334 & 732 & 0 & .0000 & 5 seeds $\times$ 432` | 0 | 0 | 0 | yes |
| 85 | I218 |  | FA_u | `334 & 732 & 0 & .0000 & 5 seeds $\times$ 432 cells \\` | .0000 | .0000 | .0000 | yes |
| 86 | I219 |  | A | `CIFAR--10--C EATA & 2160 & 1207 & 118 & 835 & 0 & .0000` | 1207 | 1207 | **1199** | yes |
| 86 | I219 |  | F | `EATA & 2160 & 1207 & 118 & 835 & 0 & .0000 &` | 118 | 118 | **107** | yes |
| 86 | I219 |  | U | `2160 & 1207 & 118 & 835 & 0 & .0000 & 5 seeds` | 835 | 835 | **854** | yes |
| 86 | I219 |  | false A | `1207 & 118 & 835 & 0 & .0000 & 5 seeds $\times$ 432` | 0 | 0 | 0 | yes |
| 86 | I219 |  | FA_u | `118 & 835 & 0 & .0000 & 5 seeds $\times$ 432 cells \\` | .0000 | .0000 | .0000 | yes |
| 87 | I220 |  | A | `CIFAR--10--C SAR & 2160 & 1430 & 0 & 730 & 1 & .0005` | 1430 | 1430 | **1432** | yes |
| 87 | I220 |  | F | `SAR & 2160 & 1430 & 0 & 730 & 1 & .0005 &` | 0 | 0 | 0 | yes |
| 87 | I220 |  | U | `2160 & 1430 & 0 & 730 & 1 & .0005 & 5 seeds` | 730 | 730 | **728** | yes |
| 87 | I220 |  | false A | `1430 & 0 & 730 & 1 & .0005 & 5 seeds $\times$ 432` | 1 | 1 | 1 | yes |
| 87 | I220 |  | FA_u | `0 & 730 & 1 & .0005 & 5 seeds $\times$ 432 cells \\` | .0005 | .0005 | .0005 | yes |
| 116 | I221 |  | statement | `The current-policy artifact averages run seeds and condition cells within each of the six families.` | S |  |  | yes |
| 116 | I222 |  | statement | `Table~\ref{tab:family-sens} retains every contrast, including EATA's adapt-side interval crossing zero and SAR` | S |  |  | yes |
| 116 | I223 |  | design constant or statement | `With six corruption families, the smallest attainable one-sided sign-flip $p$-value is $1/64$, so a six-way Ho` | S |  |  | yes |
| 116 | I224 |  | design constant or statement | `The reported Tent values sit at this floor: at this number of clusters the test cannot reach the 0.05 level, a` | S |  |  | yes |
| 116 | I225 |  | within-Tent Holm | `summary. The within-Tent two-contrast Holm calculation ($0.03125$) is post hoc and is not the` | 0.03125 | 0.03125 | 0.03125 | yes |
| 126 | I226 |  | adapt gap | `Tent & 0.00618 [0.00231, 0.00954] & 0.12214 [0.06304, 0.17767] & 0.09375/0.09375 \\` | 0.00618 | 0.00618 | **0.00611** | yes |
| 126 | I226 |  | adapt gap CI | `Tent & 0.00618 [0.00231, 0.00954] & 0.12214 [0.06304, 0.17767] & 0.09375/0.09375 \\` | 0.00231, 0.00954 | 0.00231, 0.00954 | **0.00219, 0.00946** | yes |
| 126 | I226 |  | freeze gap | `Tent & 0.00618 [0.00231, 0.00954] & 0.12214 [0.06304, 0.17767] & 0.09375/0.09375 \\` | 0.12214 | 0.12214 | **0.12229** | yes |
| 126 | I226 |  | freeze gap CI | `Tent & 0.00618 [0.00231, 0.00954] & 0.12214 [0.06304, 0.17767] & 0.09375/0.09375 \\` | 0.06304, 0.17767 | 0.06304, 0.17767 | **0.06319, 0.17773** | yes |
| 126 | I226 |  | Holm p (A/F) | `Tent & 0.00618 [0.00231, 0.00954] & 0.12214 [0.06304, 0.17767] & 0.09375/0.09375 \\` | 0.09375/0.09375 | 0.09375/0.09375 | 0.09375/0.09375 | yes |
| 127 | I227 |  | adapt gap | `EATA & 0.00167 [$-$0.00127, 0.00438] & 0.12973 [0.06901, 0.18748] & 0.31250/0.09375 \\` | 0.00167 | 0.00167 | **0.00156** | yes |
| 127 | I227 |  | adapt gap CI | `EATA & 0.00167 [$-$0.00127, 0.00438] & 0.12973 [0.06901, 0.18748] & 0.31250/0.09375 \\` | $-$0.00127, 0.00438 | $-$0.00127, 0.00438 | **$-$0.00155, 0.00435** | yes |
| 127 | I227 |  | freeze gap | `EATA & 0.00167 [$-$0.00127, 0.00438] & 0.12973 [0.06901, 0.18748] & 0.31250/0.09375 \\` | 0.12973 | 0.12973 | **0.12967** | yes |
| 127 | I227 |  | freeze gap CI | `EATA & 0.00167 [$-$0.00127, 0.00438] & 0.12973 [0.06901, 0.18748] & 0.31250/0.09375 \\` | 0.06901, 0.18748 | 0.06901, 0.18748 | **0.06879, 0.18746** | yes |
| 127 | I227 |  | Holm p (A/F) | `EATA & 0.00167 [$-$0.00127, 0.00438] & 0.12973 [0.06901, 0.18748] & 0.31250/0.09375 \\` | 0.31250/0.09375 | 0.31250/0.09375 | **0.37500/0.09375** | yes |
| 128 | I228 |  | adapt gap | `SAR & $-$0.00133 [$-$0.00274, $-$0.00016] & 0.13881 [0.08003, 0.19685] & 0.90625/0.09375 \\` | $-$0.00133 | $-$0.00133 | **$-$0.00131** | yes |
| 128 | I228 |  | adapt gap CI | `SAR & $-$0.00133 [$-$0.00274, $-$0.00016] & 0.13881 [0.08003, 0.19685] & 0.90625/0.09375 \\` | $-$0.00274, $-$0.00016 | $-$0.00274, $-$0.00016 | **$-$0.00272, $-$0.00014** | yes |
| 128 | I228 |  | freeze gap | `SAR & $-$0.00133 [$-$0.00274, $-$0.00016] & 0.13881 [0.08003, 0.19685] & 0.90625/0.09375 \\` | 0.13881 | 0.13881 | **0.13883** | yes |
| 128 | I228 |  | freeze gap CI | `SAR & $-$0.00133 [$-$0.00274, $-$0.00016] & 0.13881 [0.08003, 0.19685] & 0.90625/0.09375 \\` | 0.08003, 0.19685 | 0.08003, 0.19685 | **0.08008, 0.19687** | yes |
| 128 | I228 |  | Holm p (A/F) | `SAR & $-$0.00133 [$-$0.00274, $-$0.00016] & 0.13881 [0.08003, 0.19685] & 0.90625/0.09375 \\` | 0.90625/0.09375 | 0.90625/0.09375 | 0.90625/0.09375 | yes |
| 135 | I229 |  | design constant or statement | `Table~\ref{tab:family-inclusion} reports retrospective interval inclusion and decision exposure across corrupt` | S |  |  | yes |
| 137 | I230 |  | number 1 of 6 in the sentence | `over 100 others KGA made 0 to 3 false adaptations for Tent, 0 to 1 for EATA and 0 to 1 for SAR (Section~S23.7)` | 0 | 0 | 0 | yes |
| 137 | I230 |  | number 2 of 6 in the sentence | `over 100 others KGA made 0 to 3 false adaptations for Tent, 0 to 1 for EATA and 0 to 1 for SAR (Section~S23.7)` | 3 | 3 | 3 | yes |
| 137 | I230 |  | number 3 of 6 in the sentence | `over 100 others KGA made 0 to 3 false adaptations for Tent, 0 to 1 for EATA and 0 to 1 for SAR (Section~S23.7)` | 0 | 0 | 0 | yes |
| 137 | I230 |  | number 4 of 6 in the sentence | `over 100 others KGA made 0 to 3 false adaptations for Tent, 0 to 1 for EATA and 0 to 1 for SAR (Section~S23.7)` | 1 | 1 | **2** | yes |
| 137 | I230 |  | number 5 of 6 in the sentence | `over 100 others KGA made 0 to 3 false adaptations for Tent, 0 to 1 for EATA and 0 to 1 for SAR (Section~S23.7)` | 0 | 0 | 0 | yes |
| 137 | I230 |  | number 6 of 6 in the sentence | `over 100 others KGA made 0 to 3 false adaptations for Tent, 0 to 1 for EATA and 0 to 1 for SAR (Section~S23.7)` | 1 | 1 | **2** | yes |
| 147 | I231 |  | inclusion | `TENT & contrast & 360 & 0.8111 & 0.0468 & 0.6917 & 0/180; 0.0000` | 0.8111 | 0.8111 | **0.8083** | yes |
| 147 | I231 |  | mean width | `contrast & 360 & 0.8111 & 0.0468 & 0.6917 & 0/180; 0.0000 & 0/69;` | 0.0468 | 0.0468 | **0.0474** | yes |
| 147 | I231 |  | commitment | `360 & 0.8111 & 0.0468 & 0.6917 & 0/180; 0.0000 & 0/69; 0.0000 \\` | 0.6917 | 0.6917 | **0.6861** | yes |
| 147 | I231 |  | false A/A; FA_c | `360 & 0.8111 & 0.0468 & 0.6917 & 0/180; 0.0000 & 0/69; 0.0000 \\` | 0/180; 0.0000 | 0/180; 0.0000 | 0/180; 0.0000 | yes |
| 147 | I231 |  | false F/F; FF_c | `360 & 0.8111 & 0.0468 & 0.6917 & 0/180; 0.0000 & 0/69; 0.0000 \\` | 0/69; 0.0000 | 0/69; 0.0000 | **0/67; 0.0000** | yes |
| 148 | I232 |  | inclusion | `TENT & defocus\_blur & 360 & 0.9389 & 0.0472 & 0.7111 & 0/180; 0.0000` | 0.9389 | 0.9389 | **0.9500** | yes |
| 148 | I232 |  | mean width | `defocus\_blur & 360 & 0.9389 & 0.0472 & 0.7111 & 0/180; 0.0000 & 0/76;` | 0.0472 | 0.0472 | **0.0475** | yes |
| 148 | I232 |  | commitment | `360 & 0.9389 & 0.0472 & 0.7111 & 0/180; 0.0000 & 0/76; 0.0000 \\` | 0.7111 | 0.7111 | **0.7056** | yes |
| 148 | I232 |  | false A/A; FA_c | `360 & 0.9389 & 0.0472 & 0.7111 & 0/180; 0.0000 & 0/76; 0.0000 \\` | 0/180; 0.0000 | 0/180; 0.0000 | 0/180; 0.0000 | yes |
| 148 | I232 |  | false F/F; FF_c | `360 & 0.9389 & 0.0472 & 0.7111 & 0/180; 0.0000 & 0/76; 0.0000 \\` | 0/76; 0.0000 | 0/76; 0.0000 | **0/74; 0.0000** | yes |
| 149 | I233 |  | inclusion | `TENT & fog & 360 & 0.9278 & 0.0469 & 0.6944 & 0/180; 0.0000` | 0.9278 | 0.9278 | **0.9333** | yes |
| 149 | I233 |  | mean width | `fog & 360 & 0.9278 & 0.0469 & 0.6944 & 0/180; 0.0000 & 0/70;` | 0.0469 | 0.0469 | **0.0474** | yes |
| 149 | I233 |  | commitment | `360 & 0.9278 & 0.0469 & 0.6944 & 0/180; 0.0000 & 0/70; 0.0000 \\` | 0.6944 | 0.6944 | **0.6917** | yes |
| 149 | I233 |  | false A/A; FA_c | `360 & 0.9278 & 0.0469 & 0.6944 & 0/180; 0.0000 & 0/70; 0.0000 \\` | 0/180; 0.0000 | 0/180; 0.0000 | 0/180; 0.0000 | yes |
| 149 | I233 |  | false F/F; FF_c | `360 & 0.9278 & 0.0469 & 0.6944 & 0/180; 0.0000 & 0/70; 0.0000 \\` | 0/70; 0.0000 | 0/70; 0.0000 | **0/69; 0.0000** | yes |
| 150 | I234 |  | inclusion | `TENT & gaussian\_noise & 360 & 0.8750 & 0.0471 & 0.8500 & 0/305; 0.0000` | 0.8750 | 0.8750 | **0.8667** | yes |
| 150 | I234 |  | mean width | `gaussian\_noise & 360 & 0.8750 & 0.0471 & 0.8500 & 0/305; 0.0000 & 0/1;` | 0.0471 | 0.0471 | **0.0475** | yes |
| 150 | I234 |  | commitment | `360 & 0.8750 & 0.0471 & 0.8500 & 0/305; 0.0000 & 0/1; 0.0000 \\` | 0.8500 | 0.8500 | 0.8500 | yes |
| 150 | I234 |  | false A/A; FA_c | `360 & 0.8750 & 0.0471 & 0.8500 & 0/305; 0.0000 & 0/1; 0.0000 \\` | 0/305; 0.0000 | 0/305; 0.0000 | **0/304; 0.0000** | yes |
| 150 | I234 |  | false F/F; FF_c | `360 & 0.8750 & 0.0471 & 0.8500 & 0/305; 0.0000 & 0/1; 0.0000 \\` | 0/1; 0.0000 | 0/1; 0.0000 | **1/2; 0.5000** | yes |
| 151 | I235 |  | inclusion | `TENT & jpeg\_compression & 360 & 0.9611 & 0.0466 & 0.3500 & 0/69; 0.0000` | 0.9611 | 0.9611 | 0.9611 | yes |
| 151 | I235 |  | mean width | `jpeg\_compression & 360 & 0.9611 & 0.0466 & 0.3500 & 0/69; 0.0000 & 0/57;` | 0.0466 | 0.0466 | **0.0472** | yes |
| 151 | I235 |  | commitment | `360 & 0.9611 & 0.0466 & 0.3500 & 0/69; 0.0000 & 0/57; 0.0000 \\` | 0.3500 | 0.3500 | **0.3444** | yes |
| 151 | I235 |  | false A/A; FA_c | `360 & 0.9611 & 0.0466 & 0.3500 & 0/69; 0.0000 & 0/57; 0.0000 \\` | 0/69; 0.0000 | 0/69; 0.0000 | **0/70; 0.0000** | yes |
| 151 | I235 |  | false F/F; FF_c | `360 & 0.9611 & 0.0466 & 0.3500 & 0/69; 0.0000 & 0/57; 0.0000 \\` | 0/57; 0.0000 | 0/57; 0.0000 | **0/54; 0.0000** | yes |
| 152 | I236 |  | inclusion | `TENT & pixelate & 360 & 0.9139 & 0.0466 & 0.6694 & 0/180; 0.0000` | 0.9139 | 0.9139 | **0.9333** | yes |
| 152 | I236 |  | mean width | `pixelate & 360 & 0.9139 & 0.0466 & 0.6694 & 0/180; 0.0000 & 0/61;` | 0.0466 | 0.0466 | **0.0473** | yes |
| 152 | I236 |  | commitment | `360 & 0.9139 & 0.0466 & 0.6694 & 0/180; 0.0000 & 0/61; 0.0000 \\` | 0.6694 | 0.6694 | **0.6722** | yes |
| 152 | I236 |  | false A/A; FA_c | `360 & 0.9139 & 0.0466 & 0.6694 & 0/180; 0.0000 & 0/61; 0.0000 \\` | 0/180; 0.0000 | 0/180; 0.0000 | 0/180; 0.0000 | yes |
| 152 | I236 |  | false F/F; FF_c | `360 & 0.9139 & 0.0466 & 0.6694 & 0/180; 0.0000 & 0/61; 0.0000 \\` | 0/61; 0.0000 | 0/61; 0.0000 | **0/62; 0.0000** | yes |
| 153 | I237 |  | inclusion | `EATA & contrast & 360 & 0.8417 & 0.0381 & 0.5778 & 0/180; 0.0000` | 0.8417 | 0.8417 | **0.8333** | yes |
| 153 | I237 |  | mean width | `contrast & 360 & 0.8417 & 0.0381 & 0.5778 & 0/180; 0.0000 & 0/28;` | 0.0381 | 0.0381 | **0.0391** | yes |
| 153 | I237 |  | commitment | `360 & 0.8417 & 0.0381 & 0.5778 & 0/180; 0.0000 & 0/28; 0.0000 \\` | 0.5778 | 0.5778 | **0.5750** | yes |
| 153 | I237 |  | false A/A; FA_c | `360 & 0.8417 & 0.0381 & 0.5778 & 0/180; 0.0000 & 0/28; 0.0000 \\` | 0/180; 0.0000 | 0/180; 0.0000 | 0/180; 0.0000 | yes |
| 153 | I237 |  | false F/F; FF_c | `360 & 0.8417 & 0.0381 & 0.5778 & 0/180; 0.0000 & 0/28; 0.0000 \\` | 0/28; 0.0000 | 0/28; 0.0000 | **0/27; 0.0000** | yes |
| 154 | I238 |  | inclusion | `EATA & defocus\_blur & 360 & 0.9194 & 0.0385 & 0.5944 & 0/180; 0.0000` | 0.9194 | 0.9194 | 0.9194 | yes |
| 154 | I238 |  | mean width | `defocus\_blur & 360 & 0.9194 & 0.0385 & 0.5944 & 0/180; 0.0000 & 0/34;` | 0.0385 | 0.0385 | **0.0393** | yes |
| 154 | I238 |  | commitment | `360 & 0.9194 & 0.0385 & 0.5944 & 0/180; 0.0000 & 0/34; 0.0000 \\` | 0.5944 | 0.5944 | **0.5750** | yes |
| 154 | I238 |  | false A/A; FA_c | `360 & 0.9194 & 0.0385 & 0.5944 & 0/180; 0.0000 & 0/34; 0.0000 \\` | 0/180; 0.0000 | 0/180; 0.0000 | 0/180; 0.0000 | yes |
| 154 | I238 |  | false F/F; FF_c | `360 & 0.9194 & 0.0385 & 0.5944 & 0/180; 0.0000 & 0/34; 0.0000 \\` | 0/34; 0.0000 | 0/34; 0.0000 | **0/27; 0.0000** | yes |
| 155 | I239 |  | inclusion | `EATA & fog & 360 & 0.9000 & 0.0387 & 0.5778 & 0/180; 0.0000` | 0.9000 | 0.9000 | **0.9194** | yes |
| 155 | I239 |  | mean width | `fog & 360 & 0.9000 & 0.0387 & 0.5778 & 0/180; 0.0000 & 0/28;` | 0.0387 | 0.0387 | **0.0393** | yes |
| 155 | I239 |  | commitment | `360 & 0.9000 & 0.0387 & 0.5778 & 0/180; 0.0000 & 0/28; 0.0000 \\` | 0.5778 | 0.5778 | **0.5750** | yes |
| 155 | I239 |  | false A/A; FA_c | `360 & 0.9000 & 0.0387 & 0.5778 & 0/180; 0.0000 & 0/28; 0.0000 \\` | 0/180; 0.0000 | 0/180; 0.0000 | 0/180; 0.0000 | yes |
| 155 | I239 |  | false F/F; FF_c | `360 & 0.9000 & 0.0387 & 0.5778 & 0/180; 0.0000 & 0/28; 0.0000 \\` | 0/28; 0.0000 | 0/28; 0.0000 | **0/27; 0.0000** | yes |
| 156 | I240 |  | inclusion | `EATA & gaussian\_noise & 360 & 0.8722 & 0.0386 & 0.9750 & 0/350; 0.0000` | 0.8722 | 0.8722 | **0.8806** | yes |
| 156 | I240 |  | mean width | `gaussian\_noise & 360 & 0.8722 & 0.0386 & 0.9750 & 0/350; 0.0000 & 1/1;` | 0.0386 | 0.0386 | **0.0396** | yes |
| 156 | I240 |  | commitment | `360 & 0.8722 & 0.0386 & 0.9750 & 0/350; 0.0000 & 1/1; 1.0000 \\` | 0.9750 | 0.9750 | 0.9750 | yes |
| 156 | I240 |  | false A/A; FA_c | `360 & 0.8722 & 0.0386 & 0.9750 & 0/350; 0.0000 & 1/1; 1.0000 \\` | 0/350; 0.0000 | 0/350; 0.0000 | 0/350; 0.0000 | yes |
| 156 | I240 |  | false F/F; FF_c | `360 & 0.8722 & 0.0386 & 0.9750 & 0/350; 0.0000 & 1/1; 1.0000 \\` | 1/1; 1.0000 | 1/1; 1.0000 | 1/1; 1.0000 | yes |
| 157 | I241 |  | inclusion | `EATA & jpeg\_compression & 360 & 0.9806 & 0.0390 & 0.4056 & 0/137; 0.0000` | 0.9806 | 0.9806 | **0.9833** | yes |
| 157 | I241 |  | mean width | `jpeg\_compression & 360 & 0.9806 & 0.0390 & 0.4056 & 0/137; 0.0000 & 0/9;` | 0.0390 | 0.0390 | **0.0400** | yes |
| 157 | I241 |  | commitment | `360 & 0.9806 & 0.0390 & 0.4056 & 0/137; 0.0000 & 0/9; 0.0000 \\` | 0.4056 | 0.4056 | **0.3778** | yes |
| 157 | I241 |  | false A/A; FA_c | `360 & 0.9806 & 0.0390 & 0.4056 & 0/137; 0.0000 & 0/9; 0.0000 \\` | 0/137; 0.0000 | 0/137; 0.0000 | **0/129; 0.0000** | yes |
| 157 | I241 |  | false F/F; FF_c | `360 & 0.9806 & 0.0390 & 0.4056 & 0/137; 0.0000 & 0/9; 0.0000 \\` | 0/9; 0.0000 | 0/9; 0.0000 | **0/7; 0.0000** | yes |
| 158 | I242 |  | inclusion | `EATA & pixelate & 360 & 0.9222 & 0.0392 & 0.5500 & 0/180; 0.0000` | 0.9222 | 0.9222 | **0.9306** | yes |
| 158 | I242 |  | mean width | `pixelate & 360 & 0.9222 & 0.0392 & 0.5500 & 0/180; 0.0000 & 0/18;` | 0.0392 | 0.0392 | **0.0397** | yes |
| 158 | I242 |  | commitment | `360 & 0.9222 & 0.0392 & 0.5500 & 0/180; 0.0000 & 0/18; 0.0000 \\` | 0.5500 | 0.5500 | 0.5500 | yes |
| 158 | I242 |  | false A/A; FA_c | `360 & 0.9222 & 0.0392 & 0.5500 & 0/180; 0.0000 & 0/18; 0.0000 \\` | 0/180; 0.0000 | 0/180; 0.0000 | 0/180; 0.0000 | yes |
| 158 | I242 |  | false F/F; FF_c | `360 & 0.9222 & 0.0392 & 0.5500 & 0/180; 0.0000 & 0/18; 0.0000 \\` | 0/18; 0.0000 | 0/18; 0.0000 | 0/18; 0.0000 | yes |
| 159 | I243 |  | inclusion | `SAR & contrast & 360 & 0.8389 & 0.0280 & 0.5000 & 0/180; 0.0000` | 0.8389 | 0.8389 | **0.8528** | yes |
| 159 | I243 |  | mean width | `contrast & 360 & 0.8389 & 0.0280 & 0.5000 & 0/180; 0.0000 & 0/0;` | 0.0280 | 0.0280 | **0.0281** | yes |
| 159 | I243 |  | commitment | `360 & 0.8389 & 0.0280 & 0.5000 & 0/180; 0.0000 & 0/0; -- \\` | 0.5000 | 0.5000 | **0.5028** | yes |
| 159 | I243 |  | false A/A; FA_c | `360 & 0.8389 & 0.0280 & 0.5000 & 0/180; 0.0000 & 0/0; -- \\` | 0/180; 0.0000 | 0/180; 0.0000 | **0/181; 0.0000** | yes |
| 159 | I243 |  | false F/F; FF_c | `360 & 0.8389 & 0.0280 & 0.5000 & 0/180; 0.0000 & 0/0; -- \\` | 0/0; -- | 0/0; -- | 0/0; -- | yes |
| 160 | I244 |  | inclusion | `SAR & defocus\_blur & 360 & 0.9222 & 0.0278 & 0.5000 & 0/180; 0.0000` | 0.9222 | 0.9222 | **0.9250** | yes |
| 160 | I244 |  | mean width | `defocus\_blur & 360 & 0.9222 & 0.0278 & 0.5000 & 0/180; 0.0000 & 0/0;` | 0.0278 | 0.0278 | **0.0280** | yes |
| 160 | I244 |  | commitment | `360 & 0.9222 & 0.0278 & 0.5000 & 0/180; 0.0000 & 0/0; -- \\` | 0.5000 | 0.5000 | 0.5000 | yes |
| 160 | I244 |  | false A/A; FA_c | `360 & 0.9222 & 0.0278 & 0.5000 & 0/180; 0.0000 & 0/0; -- \\` | 0/180; 0.0000 | 0/180; 0.0000 | 0/180; 0.0000 | yes |
| 160 | I244 |  | false F/F; FF_c | `360 & 0.9222 & 0.0278 & 0.5000 & 0/180; 0.0000 & 0/0; -- \\` | 0/0; -- | 0/0; -- | 0/0; -- | yes |
| 161 | I245 |  | inclusion | `SAR & fog & 360 & 0.9167 & 0.0278 & 0.5000 & 0/180; 0.0000` | 0.9167 | 0.9167 | **0.9194** | yes |
| 161 | I245 |  | mean width | `fog & 360 & 0.9167 & 0.0278 & 0.5000 & 0/180; 0.0000 & 0/0;` | 0.0278 | 0.0278 | **0.0281** | yes |
| 161 | I245 |  | commitment | `360 & 0.9167 & 0.0278 & 0.5000 & 0/180; 0.0000 & 0/0; -- \\` | 0.5000 | 0.5000 | 0.5000 | yes |
| 161 | I245 |  | false A/A; FA_c | `360 & 0.9167 & 0.0278 & 0.5000 & 0/180; 0.0000 & 0/0; -- \\` | 0/180; 0.0000 | 0/180; 0.0000 | 0/180; 0.0000 | yes |
| 161 | I245 |  | false F/F; FF_c | `360 & 0.9167 & 0.0278 & 0.5000 & 0/180; 0.0000 & 0/0; -- \\` | 0/0; -- | 0/0; -- | 0/0; -- | yes |
| 162 | I246 |  | inclusion | `SAR & gaussian\_noise & 360 & 0.8028 & 0.0279 & 1.0000 & 0/360; 0.0000` | 0.8028 | 0.8028 | **0.8083** | yes |
| 162 | I246 |  | mean width | `gaussian\_noise & 360 & 0.8028 & 0.0279 & 1.0000 & 0/360; 0.0000 & 0/0;` | 0.0279 | 0.0279 | **0.0280** | yes |
| 162 | I246 |  | commitment | `360 & 0.8028 & 0.0279 & 1.0000 & 0/360; 0.0000 & 0/0; -- \\` | 1.0000 | 1.0000 | 1.0000 | yes |
| 162 | I246 |  | false A/A; FA_c | `360 & 0.8028 & 0.0279 & 1.0000 & 0/360; 0.0000 & 0/0; -- \\` | 0/360; 0.0000 | 0/360; 0.0000 | 0/360; 0.0000 | yes |
| 162 | I246 |  | false F/F; FF_c | `360 & 0.8028 & 0.0279 & 1.0000 & 0/360; 0.0000 & 0/0; -- \\` | 0/0; -- | 0/0; -- | 0/0; -- | yes |
| 163 | I247 |  | inclusion | `SAR & jpeg\_compression & 360 & 0.9722 & 0.0279 & 0.9306 & 0/335; 0.0000` | 0.9722 | 0.9722 | **0.9639** | yes |
| 163 | I247 |  | mean width | `jpeg\_compression & 360 & 0.9722 & 0.0279 & 0.9306 & 0/335; 0.0000 & 0/0;` | 0.0279 | 0.0279 | **0.0280** | yes |
| 163 | I247 |  | commitment | `360 & 0.9722 & 0.0279 & 0.9306 & 0/335; 0.0000 & 0/0; -- \\` | 0.9306 | 0.9306 | **0.9333** | yes |
| 163 | I247 |  | false A/A; FA_c | `360 & 0.9722 & 0.0279 & 0.9306 & 0/335; 0.0000 & 0/0; -- \\` | 0/335; 0.0000 | 0/335; 0.0000 | **0/336; 0.0000** | yes |
| 163 | I247 |  | false F/F; FF_c | `360 & 0.9722 & 0.0279 & 0.9306 & 0/335; 0.0000 & 0/0; -- \\` | 0/0; -- | 0/0; -- | 0/0; -- | yes |
| 164 | I248 |  | inclusion | `SAR & pixelate & 360 & 0.9167 & 0.0281 & 0.5417 & 1/195; 0.0051` | 0.9167 | 0.9167 | **0.9222** | yes |
| 164 | I248 |  | mean width | `pixelate & 360 & 0.9167 & 0.0281 & 0.5417 & 1/195; 0.0051 & 0/0;` | 0.0281 | 0.0281 | **0.0282** | yes |
| 164 | I248 |  | commitment | `360 & 0.9167 & 0.0281 & 0.5417 & 1/195; 0.0051 & 0/0; -- \\` | 0.5417 | 0.5417 | 0.5417 | yes |
| 164 | I248 |  | false A/A; FA_c | `360 & 0.9167 & 0.0281 & 0.5417 & 1/195; 0.0051 & 0/0; -- \\` | 1/195; 0.0051 | 1/195; 0.0051 | 1/195; 0.0051 | yes |
| 164 | I248 |  | false F/F; FF_c | `360 & 0.9167 & 0.0281 & 0.5417 & 1/195; 0.0051 & 0/0; -- \\` | 0/0; -- | 0/0; -- | 0/0; -- | yes |

### supp/suppG_K.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 19 | I249 |  | statement | `CIFAR-10-C & replayable & per-condition $\Dcell$, $\Dhat$, radius, action; 5 seeds; 3 candidates & related gri` | S |  |  | yes |

### supp/suppL_S.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 63 | I250 |  | statement | `The CIFAR primary rows and the supplementary reconciled point estimates have one numerical source: the canonic` | S |  |  | yes |
| 63 | I251 |  | Holm, both Tent contrasts | `candidate-by-baseline contrasts gives} reference values of 0.09375 for both Tent comparisons, but the corrupti` | 0.09375 | 0.09375 | 0.09375 | yes |
| 63 | I252 |  | design constant or statement | `\rev{The six contrasts were listed in a protocol file dated 11 June 2026, after a first run on the same 432-co` | S |  |  | yes |
| 63 | I253 |  | design constant or statement | `The file entered version control on 12 June, just after the first four seeds of the multi-seed run.` | S |  |  | yes |
| 63 | I254 |  | statement | `The earlier Tent cluster artifact and \rev{the archived comparison with our own ``POEM-style'' and ``AETTA-sty` | S |  |  | yes |
| 65 | I255 |  | design constant or statement | `(1) \emph{Primary CIFAR-10-C (\rev{Table~6} of the main text):}` | S |  |  | yes |
| 65 | I256 |  | design constant or statement | `Per seed: 432 records, five score folds of 86 or 87, 104 residual-calibration records and 242 or 241 estimator` | S |  |  | yes |
| 65 | I257 |  | design constant or statement | `241 estimator-fit records. Calibration rank is $\lceil (104+1)(1-0.10)\rceil = 95$. Exact literal candidate/se` | S |  |  | yes |
| 65 | I258 |  | design constant or statement | `Exact literal candidate/seed/condition identifiers determine disjoint folds; each pooled row has weight $1/216` | S |  |  | yes |
| 65 | I259 |  | design constant or statement | `The earlier Protocol-A description with pool 431 and rank 389 is a historical procedure and does not apply to ` | S |  |  | yes |
| 65 | I260 |  | statement | `A pinned-runtime replay reproduced all Tent predictions, radii and actions for five seeds; changing one scored` | S |  |  | yes |
| 65 | I261 |  | design constant or statement | `(2) \emph{Current synchronized baselines (\rev{Table~8} of the main text):}` | S |  |  | yes |
| 65 | I262 |  | design constant or statement | `Tent, six internal decision rules on the same canonical paired scores and current predictions as item (1), und` | S |  |  | yes |
| 65 | I263 |  | design constant or statement | `The replay used exact five-seed refitting and five outcome interventions in Python 3.12.13, NumPy 2.4.4 and sc` | S |  |  | no |
| 65 | I264 |  | design constant or statement | `and scikit-learn 1.8.0. Both fixed-policy regrets match item (1) exactly. The historical synchronized tables` | S |  |  | yes |
| 65 | I265 |  | design constant or statement | `The historical synchronized tables are excluded from current results: their cited archive has 270 cells per se` | S |  |  | no |
| 65 | I266 |  | statement | `The replay script verifies its inputs against stored hashes and does not refit or tune` | S |  |  | yes |
| 86 | I267 |  | vs always adapt | `families (2,160 cells) & 2,160 & $+0.0062$ [0.0023, 0.0095] & $+0.1221$ [0.0630, 0.1777] \\` | +0.0062 | +0.0062 | **+0.0061** | yes |
| 86 | I267 |  | vs always adapt CI | `families (2,160 cells) & 2,160 & $+0.0062$ [0.0023, 0.0095] & $+0.1221$ [0.0630, 0.1777] \\` | 0.0023, 0.0095 | 0.0023, 0.0095 | **0.0022, 0.0095** | yes |
| 86 | I267 |  | vs always freeze | `families (2,160 cells) & 2,160 & $+0.0062$ [0.0023, 0.0095] & $+0.1221$ [0.0630, 0.1777] \\` | +0.1221 | +0.1221 | **+0.1223** | yes |
| 86 | I267 |  | vs always freeze CI | `families (2,160 cells) & 2,160 & $+0.0062$ [0.0023, 0.0095] & $+0.1221$ [0.0630, 0.1777] \\` | 0.0630, 0.1777 | 0.0630, 0.1777 | **0.0632, 0.1777** | yes |
| 87 | I268 |  | Holm p, adapt contrast | `\multicolumn{5}{l}{\quad Verdict: $p = 0.0938$ (Holm floor for six clusters); positive empirical gain; Holm` | 0.0938 | 0.0938 | 0.0938 | yes |
| 88 | I269 |  | vs always adapt | `families (2,160 cells) & 2,160 & $+0.0017$ [$-$0.0013, 0.0044] & $+0.1297$ [0.0690, 0.1875] \\` | +0.0017 | +0.0017 | **+0.0016** | yes |
| 88 | I269 |  | vs always adapt CI | `families (2,160 cells) & 2,160 & $+0.0017$ [$-$0.0013, 0.0044] & $+0.1297$ [0.0690, 0.1875] \\` | $-$0.0013, 0.0044 | $-$0.0013, 0.0044 | **$-$0.0015, 0.0043** | yes |
| 88 | I269 |  | vs always freeze | `families (2,160 cells) & 2,160 & $+0.0017$ [$-$0.0013, 0.0044] & $+0.1297$ [0.0690, 0.1875] \\` | +0.1297 | +0.1297 | +0.1297 | yes |
| 88 | I269 |  | vs always freeze CI | `families (2,160 cells) & 2,160 & $+0.0017$ [$-$0.0013, 0.0044] & $+0.1297$ [0.0690, 0.1875] \\` | 0.0690, 0.1875 | 0.0690, 0.1875 | **0.0688, 0.1875** | yes |
| 89 | I270 |  | Holm p, adapt contrast | `\multicolumn{5}{l}{\quad Verdict: $p = 0.3125$; empirical gain positive; CI spans zero} \\` | 0.3125 | 0.3125 | **0.3750** | yes |
| 90 | I271 |  | vs always adapt | `families (2,160 cells) & 2,160 & $-0.0013$ [$-$0.0027, $-$0.0002] & $+0.1388$ [0.0800, 0.1969] \\` | -0.0013 | -0.0013 | -0.0013 | yes |
| 90 | I271 |  | vs always adapt CI | `families (2,160 cells) & 2,160 & $-0.0013$ [$-$0.0027, $-$0.0002] & $+0.1388$ [0.0800, 0.1969] \\` | $-$0.0027, $-$0.0002 | $-$0.0027, $-$0.0002 | **$-$0.0027, $-$0.0001** | yes |
| 90 | I271 |  | vs always freeze | `families (2,160 cells) & 2,160 & $-0.0013$ [$-$0.0027, $-$0.0002] & $+0.1388$ [0.0800, 0.1969] \\` | +0.1388 | +0.1388 | +0.1388 | yes |
| 90 | I271 |  | vs always freeze CI | `families (2,160 cells) & 2,160 & $-0.0013$ [$-$0.0027, $-$0.0002] & $+0.1388$ [0.0800, 0.1969] \\` | 0.0800, 0.1969 | 0.0800, 0.1969 | **0.0801, 0.1969** | yes |
| 91 | I272 |  | Holm p, adapt contrast | `\multicolumn{5}{l}{\quad Verdict: $p = 0.9062$; conservative regret tradeoff; adapt favored} \\` | 0.9062 | 0.9062 | 0.9062 | yes |
| 127 | I273 |  | design constant or statement | `The provenance audit matches all 106 canonical source/compact hash pairs, all 10 recoverable configuration has` | S |  |  | no |
| 131 | I274 |  | design constant or statement | `The study in Section~8.7 of the main text uses 32 allowlisted, hash-bound inputs from opened historical record` | S |  |  | yes |
| 139 | I275 |  | EATA error groups | `The corresponding unconditional group rates are 8/216 for EATA, 19/216 for SAR, and 0/216` | 8/216 | 8/216 | **4/216** | yes |
| 139 | I275 |  | SAR error groups | `group rates are 8/216 for EATA, 19/216 for SAR, and 0/216 for Tent (Table~\ref{tab:group-risk}).` | 19/216 | 19/216 | 19/216 | yes |
| 139 | I275 |  | Tent error groups | `for EATA, 19/216 for SAR, and 0/216 for Tent (Table~\ref{tab:group-risk}). In contrast, the 10\%` | 0/216 | 0/216 | 0/216 | yes |
| 139 | I276 |  | design constant or statement | `In contrast, the 10\% arm exposes no groups, so its conditional risk is undefined rather than zero.` | S |  |  | yes |
| 149 | I277 |  | exposed groups | `EATA & 216 & 107 & 8 & 7.48\% & 1.08\% \\` | 107 | 107 | **105** | yes |
| 149 | I277 |  | error groups | `EATA & 216 & 107 & 8 & 7.48\% & 1.08\% \\` | 8 | 8 | **4** | yes |
| 149 | I277 |  | conditional group error | `EATA & 216 & 107 & 8 & 7.48\% & 1.08\% \\` | 7.48\% | 7.48\% | **3.81\%** | yes |
| 149 | I277 |  | cell error | `EATA & 216 & 107 & 8 & 7.48\% & 1.08\% \\` | 1.08\% | 1.08\% | **0.50\%** | yes |
| 150 | I278 |  | exposed groups | `SAR & 216 & 180 & 19 & 10.56\% & 1.59\% \\` | 180 | 180 | 180 | yes |
| 150 | I278 |  | error groups | `SAR & 216 & 180 & 19 & 10.56\% & 1.59\% \\` | 19 | 19 | 19 | yes |
| 150 | I278 |  | conditional group error | `SAR & 216 & 180 & 19 & 10.56\% & 1.59\% \\` | 10.56\% | 10.56\% | 10.56\% | yes |
| 150 | I278 |  | cell error | `SAR & 216 & 180 & 19 & 10.56\% & 1.59\% \\` | 1.59\% | 1.59\% | 1.59\% | yes |
| 151 | I279 |  | exposed groups | `Tent & 216 & 65 & 0 & 0.00\% & 0.00\% \\` | 65 | 65 | **54** | yes |
| 151 | I279 |  | error groups | `Tent & 216 & 65 & 0 & 0.00\% & 0.00\% \\` | 0 | 0 | 0 | yes |
| 151 | I279 |  | conditional group error | `Tent & 216 & 65 & 0 & 0.00\% & 0.00\% \\` | 0.00\% | 0.00\% | 0.00\% | yes |
| 151 | I279 |  | cell error | `Tent & 216 & 65 & 0 & 0.00\% & 0.00\% \\` | 0.00\% | 0.00\% | 0.00\% | yes |
| 235 | I280 |  | statement | `The principal CIFAR panel and the shared-predictor study answer different questions.` | S |  |  | yes |
| 235 | I281 |  | statement | `Table~\ref{tab:reconstructed} reconstructs equally weighted mean accuracies and ordinary regret for the princi` | S |  |  | yes |
| 235 | I282 |  | Tent, pp | `The KGA minus always-adapt differences are $+0.6183$, $+0.1673$ and $-0.1326$ percentage points for Tent,` | +0.6183 | +0.6183 | **+0.6109** | yes |
| 235 | I282 |  | EATA, pp | `KGA minus always-adapt differences are $+0.6183$, $+0.1673$ and $-0.1326$ percentage points for Tent, EATA` | +0.1673 | +0.1673 | **+0.1556** | yes |
| 235 | I282 |  | SAR, pp | `always-adapt differences are $+0.6183$, $+0.1673$ and $-0.1326$ percentage points for Tent, EATA and SAR,` | -0.1326 | -0.1326 | **-0.1307** | yes |
| 235 | I283 |  | statement | `The five stream seeds reuse an archived source checkpoint and are not five independent training replications.` | S |  |  | yes |
| 237 | I284 |  | design constant or statement | `In the shared-predictor comparison, $100L_5$ assigns weight five to harmful accepted updates.` | S |  |  | yes |
| 237 | I285 |  | statement | `Scaled calibration's observed Tent advantage is smaller after matching \ADAPT{} exposure, and depends on the c` | S |  |  | yes |
| 237 | I286 |  | statement | `Paired resampling of six corruption types gives wide descriptive ranges for the unmatched point and margin com` | S |  |  | yes |
| 237 | I287 |  | advantage without JPEG, pp | `the advantage over point prediction to 0.004889 percentage points and reverses the margin comparison.` | 0.004889 | 0.004889 | **0.055500** | yes |
| 237 | I288 |  | statement | `The equal-exposure check matches selected cells within that fold using the same tie rule; it does not establis` | S |  |  | yes |
| 237 | I289 |  | statement | `All candidate, cohort and rule rows, including harmful acceptance, missed helpful opportunities, abstention an` | S |  |  | yes |
| 252 | I290 |  | constant cell | `EATA & 54.35 & 42.13 & 61.90 & 56.94 \\` | 54.35 | 54.35 | **53.84** | yes |
| 252 | I290 |  | constant group | `EATA & 54.35 & 42.13 & 61.90 & 56.94 \\` | 42.13 | 42.13 | **38.89** | yes |
| 252 | I290 |  | group-max cell | `EATA & 54.35 & 42.13 & 61.90 & 56.94 \\` | 61.90 | 61.90 | **63.43** | yes |
| 252 | I290 |  | group-max group | `EATA & 54.35 & 42.13 & 61.90 & 56.94 \\` | 56.94 | 56.94 | **55.56** | yes |
| 253 | I291 |  | constant cell | `SAR & 50.51 & 32.41 & 61.30 & 45.83 \\` | 50.51 | 50.51 | **48.80** | yes |
| 253 | I291 |  | constant group | `SAR & 50.51 & 32.41 & 61.30 & 45.83 \\` | 32.41 | 32.41 | **31.02** | yes |
| 253 | I291 |  | group-max cell | `SAR & 50.51 & 32.41 & 61.30 & 45.83 \\` | 61.30 | 61.30 | **59.63** | yes |
| 253 | I291 |  | group-max group | `SAR & 50.51 & 32.41 & 61.30 & 45.83 \\` | 45.83 | 45.83 | **46.30** | yes |
| 254 | I292 |  | constant cell | `TENT & 60.69 & 42.13 & 73.19 & 61.57 \\` | 60.69 | 60.69 | **61.53** | yes |
| 254 | I292 |  | constant group | `TENT & 60.69 & 42.13 & 73.19 & 61.57 \\` | 42.13 | 42.13 | **44.44** | yes |
| 254 | I292 |  | group-max cell | `TENT & 60.69 & 42.13 & 73.19 & 61.57 \\` | 73.19 | 73.19 | **72.45** | yes |
| 254 | I292 |  | group-max group | `TENT & 60.69 & 42.13 & 73.19 & 61.57 \\` | 61.57 | 61.57 | **63.89** | yes |
| 268 | I293 |  | frozen acc. | `EATA & 67.0931 & 79.8992 & 80.0666 & 0.1603 & 55.8796 \\` | 67.0931 | 67.0931 | 67.0931 | yes |
| 268 | I293 |  | adapted acc. | `EATA & 67.0931 & 79.8992 & 80.0666 & 0.1603 & 55.8796 \\` | 79.8992 | 79.8992 | **79.9047** | yes |
| 268 | I293 |  | KGA acc. | `EATA & 67.0931 & 79.8992 & 80.0666 & 0.1603 & 55.8796 \\` | 80.0666 | 80.0666 | **80.0604** | yes |
| 268 | I293 |  | regret pp | `EATA & 67.0931 & 79.8992 & 80.0666 & 0.1603 & 55.8796 \\` | 0.1603 | 0.1603 | **0.1707** | yes |
| 268 | I293 |  | ADAPT % | `EATA & 67.0931 & 79.8992 & 80.0666 & 0.1603 & 55.8796 \\` | 55.8796 | 55.8796 | **55.5093** | yes |
| 269 | I294 |  | frozen acc. | `SAR & 67.0931 & 81.1067 & 80.9741 & 0.1661 & 66.2037 \\` | 67.0931 | 67.0931 | 67.0931 | yes |
| 269 | I294 |  | adapted acc. | `SAR & 67.0931 & 81.1067 & 80.9741 & 0.1661 & 66.2037 \\` | 81.1067 | 81.1067 | **81.1071** | yes |
| 269 | I294 |  | KGA acc. | `SAR & 67.0931 & 81.1067 & 80.9741 & 0.1661 & 66.2037 \\` | 80.9741 | 80.9741 | **80.9763** | yes |
| 269 | I294 |  | regret pp | `SAR & 67.0931 & 81.1067 & 80.9741 & 0.1661 & 66.2037 \\` | 0.1661 | 0.1661 | **0.1643** | yes |
| 269 | I294 |  | ADAPT % | `SAR & 67.0931 & 81.1067 & 80.9741 & 0.1661 & 66.2037 \\` | 66.2037 | 66.2037 | **66.2963** | yes |
| 270 | I295 |  | frozen acc. | `TENT & 67.0931 & 78.6893 & 79.3076 & 0.1793 & 50.6481 \\` | 67.0931 | 67.0931 | 67.0931 | yes |
| 270 | I295 |  | adapted acc. | `TENT & 67.0931 & 78.6893 & 79.3076 & 0.1793 & 50.6481 \\` | 78.6893 | 78.6893 | **78.7110** | yes |
| 270 | I295 |  | KGA acc. | `TENT & 67.0931 & 78.6893 & 79.3076 & 0.1793 & 50.6481 \\` | 79.3076 | 79.3076 | **79.3219** | yes |
| 270 | I295 |  | regret pp | `TENT & 67.0931 & 78.6893 & 79.3076 & 0.1793 & 50.6481 \\` | 0.1793 | 0.1793 | **0.1806** | yes |
| 270 | I295 |  | ADAPT % | `TENT & 67.0931 & 78.6893 & 79.3076 & 0.1793 & 50.6481 \\` | 50.6481 | 50.6481 | 50.6481 | yes |
| 283 | I296 |  | mean difference | `Point & $-0.143843$ & $[-0.428565, 0.138755]$ & $-0.004889$ \\` | -0.143843 | -0.143843 | **-0.169792** | yes |
| 283 | I296 |  | 95% range | `Point & $-0.143843$ & $[-0.428565, 0.138755]$ & $-0.004889$ \\` | -0.428565, 0.138755 | -0.428565, 0.138755 | **-0.404227, 0.047044** | yes |
| 283 | I296 |  | without JPEG | `Point & $-0.143843$ & $[-0.428565, 0.138755]$ & $-0.004889$ \\` | -0.004889 | -0.004889 | **-0.055500** | yes |
| 284 | I297 |  | mean difference | `Tuned margin & $-0.083495$ & $[-0.416991, 0.188282]$ & $0.090889$ \\` | -0.083495 | -0.083495 | **-0.130509** | yes |
| 284 | I297 |  | 95% range | `Tuned margin & $-0.083495$ & $[-0.416991, 0.188282]$ & $0.090889$ \\` | -0.416991, 0.188282 | -0.416991, 0.188282 | **-0.455579, 0.078102** | yes |
| 284 | I297 |  | without JPEG | `Tuned margin & $-0.083495$ & $[-0.416991, 0.188282]$ & $0.090889$ \\` | 0.090889 | 0.090889 | **0.035222** | yes |
| 285 | I298 |  | mean difference | `Point, matched exposure & $-0.018148$ & $[-0.042500, -0.001065]$ & $-0.006528$ \\` | -0.018148 | -0.018148 | **-0.004352** | yes |
| 285 | I298 |  | 95% range | `Point, matched exposure & $-0.018148$ & $[-0.042500, -0.001065]$ & $-0.006528$ \\` | -0.042500, -0.001065 | -0.042500, -0.001065 | **-0.011991, 0.000000** | yes |
| 285 | I298 |  | without JPEG | `Point, matched exposure & $-0.018148$ & $[-0.042500, -0.001065]$ & $-0.006528$ \\` | -0.006528 | -0.006528 | **-0.004583** | yes |

### supp/suppN.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 4 | I388 |  | statement | `Sections~\ref{sec:fur-necessity}--\ref{sec:fur-episode} rerun analyses that already existed in the project rec` | S |  |  | yes |
| 4 | I389 |  | statement | `The same analyses were then applied to the current panels.` | S |  |  | yes |
| 4 | I390 |  | largest change of an action count | `each action count by at most three per candidate, although up to 13 individual` | three | three | three | yes |
| 4 | I390 |  | cells with another action, at most | `three per candidate, although up to 13 individual cells receive another action (Section~\ref{sec:fur-stability` | 13 | 13 | **8** | yes |
| 4 | I391 |  | statement | `With a corruption type held out, the counts differ from the stored Linux run by at most eight (SAR).` | S |  |  | no |
| 18 | I392 | S49 | Table S49, Cells / laws, CIFAR-10-C |  | 6,480 / 648 | 6,480 / 648 | 6,480 / 648 | yes |
| 19 | I393 | S49 | Table S49, Indistinguishable law pairs, same method, CIFAR-10-C |  | 1,450 | 1,450 | **1,446** | yes |
| 20 | I394 | S49 | Table S49, of which both signs resolved, CIFAR-10-C |  | 1,023 | 1,023 | **1,021** | yes |
| 21 | I395 | S49 | Table S49, of which opposite sign, CIFAR-10-C |  | 0 | 0 | 0 | yes |
| 23 | I396 | S49 | Table S49, Matched cell pairs, both signs resolved, CIFAR-10-C |  | 252,552 | 252,552 | **250,604** | yes |
| 24 | I397 | S49 | Table S49, opposite sign, CIFAR-10-C |  | 1,572 (0.62\%) | 1,572 (0.62\%) | **1,489 (0.59\%)** | yes |
| 25 | I398 | S49 | Table S49, expected under the permutation null, CIFAR-10-C |  | 14.9\% | 14.9\% | **14.7\%** | yes |
| 30 | I399 |  | opposite-sign pairs on CIFAR-10-C | `Such pairs exist on ImageNet-C and not on CIFAR-10-C (Table~\ref{tab:fur-necessity}).` | 0 | 0 | 0 | yes |
| 32 | I400 |  | null rate / observed rate | `opposite signs occur far less often than under the permutation null, about 24 times less on CIFAR-10-C and 1.5` | 24 | 24 | **25** | yes |
| 32 | I400 |  | statement | `so on these grids the evidence is informative about the sign. The result is an empirical analogue` | S |  | statement | yes |
| 38 | I401 |  | earlier draft, factor, violations, errors | `the declared budget was too small by a factor of 1.4 to 50.1 (49.9 in the rerun) relative to the smallest budg` | S |  | not computed (historical) | yes |
| 38 | I402 |  | statement | `That panel differs from the current one only in its SAR records; the Tent and EATA records are identical.` | S |  | statement | no |
| 38 | I403 |  | earlier draft, SAR seed 0 non-beneficial (%) | `differed sharply from the other four (53\% of its cells were non-beneficial, against 8--11\%)` | S |  | not computed (historical) | yes |
| 38 | I403 |  | SAR seeds 1-4 non-beneficial (%) | `differed sharply from the other four (53\% of its cells were non-beneficial, against 8--11\%)` | 8--11 | 8--11 | 8--11 | yes |
| 38 | I404 |  | statement | `All five SAR seeds were therefore rerun under one pinned stack, and the current panel, like every CIFAR-10-C S` | S |  | statement | no |
| 38 | I404 |  | SAR seed 0 non-beneficial (%) | `in it the first seed has 12\% non-beneficial cells and the other four are essentially unchanged` | 12 | 12 | 12 | yes |
| 38 | I405 |  | undersizing factor | `On the current panel the corresponding ranges are a factor of 1.3 to 6.5, 25.6--68.1\% and 0.14--16.53\%.` | 1.3--6.5 | 1.3--6.5 | **1.3--6.6** | yes |
| 38 | I405 |  | interval violations (%) | `On the current panel the corresponding ranges are a factor of 1.3 to 6.5, 25.6--68.1\% and 0.14--16.53\%.` | 25.6--68.1 | 25.6--68.1 | **25.8--68.3** | yes |
| 38 | I405 |  | decision errors (%) | `On the current panel the corresponding ranges are a factor of 1.3 to 6.5, 25.6--68.1\% and 0.14--16.53\%.` | 0.14--16.53 | 0.14--16.53 | **0.32--16.58** | yes |
| 38 | I406 |  | largest factor | `The factors above 6.5 do not recur. The conclusion of Section~\ref{sec:withdrawn-proxy} is unchanged` | 6.5 | 6.5 | **6.6** | yes |
| 38 | I407 |  | violations, a quarter to two thirds (%) | `a budget taken from development cells of the same grid is violated on a quarter to two thirds of the remaining` | 25.6--68.1 | 25.6--68.1 | **25.8--68.3** | yes |
| 38 | I408 |  | cells inside the budget (%) | `held-out-type percentiles, which is why it covered 93--97\% of cells and committed on fewer.` | 93--97 | 93--97 | 93--97 | yes |
| 103 | I409 |  | coverage, exchangeable-like factors | `in the class-balance protocol or in batch size, average coverage on CIFAR-10-C was 87.6--90.7\%` | 87.6--90.7 | 87.6--90.7 | **87.5--90.5** | yes |
| 103 | I409 |  | coverage, large batch held out, GBRT | `although it was 82.4\% for the GBRT margin when the large-batch setting was held out` | 82.4 | 82.4 | **81.9** | yes |
| 103 | I410 |  | coverage, unseen method | `It fell when the deployment came from an unseen adaptation method (84.8--88.0\%), adaptation strength (73.6--8` | 84.8--88.0 | 84.8--88.0 | **84.6--88.0** | yes |
| 103 | I410 |  | coverage, unseen strength | `It fell when the deployment came from an unseen adaptation method (84.8--88.0\%), adaptation strength (73.6--8` | 73.6--81.9 | 73.6--81.9 | **74.0--82.1** | yes |
| 103 | I410 |  | coverage, unseen type | `It fell when the deployment came from an unseen adaptation method (84.8--88.0\%), adaptation strength (73.6--8` | 61.3--77.5 | 61.3--77.5 | **62.3--77.5** | yes |
| 103 | I410 |  | coverage, unseen severity | `It fell when the deployment came from an unseen adaptation method (84.8--88.0\%), adaptation strength (73.6--8` | 31.6--48.8 | 31.6--48.8 | **31.8--49.8** | yes |
| 103 | I411 |  | severity 5 held out | `with severity 5 held out coverage was 8.7\% and 10.0\% for the two margins, and with severity 1 held out 54.5\` | 8.7 and 10.0 | 8.7 and 10.0 | **8.7 and 10.6** | yes |
| 103 | I411 |  | severity 1 held out | `with severity 5 held out coverage was 8.7\% and 10.0\% for the two margins, and with severity 1 held out 54.5\` | 54.5 and 87.5 | 54.5 and 87.5 | **55.0 and 89.0** | yes |
| 103 | I412 |  | no finite budget for K < 9 | `With fewer than nine histories the conformal rank gives no finite budget at this level` | True | True | True | yes |
| 103 | I412 |  | mean coverage, nine or more histories | `with nine or more the mean coverage on exchangeable splits was 90--93\%` | 90--93 | 90--93 | **90--94** | yes |
| 105 | I413 |  | statement | `Covariate-weighted calibration raised coverage under the larger CIFAR-10-C shifts at the cost of commitments.` | S |  | statement | yes |
| 105 | I414 |  | weighted coverage, severity | `On unseen severity, coverage was 100\% with no commitment at all.` | 100 | 100 | 100 | yes |
| 105 | I414 |  | weighted yield, severity | `On unseen severity, coverage was 100\% with no commitment at all.` | 0.0 | 0.0 | 0.0 | yes |
| 105 | I415 |  | weighted coverage, method | `On unseen method and strength it was 90.2\% and 95.1\% with about a third fewer commitments.` | 90.2 | 90.2 | 90.2 | yes |
| 105 | I415 |  | weighted coverage, strength | `On unseen method and strength it was 90.2\% and 95.1\% with about a third fewer commitments.` | 95.1 | 95.1 | **95.2** | yes |
| 105 | I415 |  | fewer commitments (%), about a third | `On unseen method and strength it was 90.2\% and 95.1\% with about a third fewer commitments.` | 34 and 33 | 34 and 33 | 34 and 33 | yes |
| 105 | I416 |  | weighted coverage, type | `On unseen corruption type it stayed below nominal, at 85.7\% on average and 46.6\% for defocus blur, while yie` | 85.7 | 85.7 | **85.5** | yes |
| 105 | I416 |  | weighted coverage, defocus blur | `On unseen corruption type it stayed below nominal, at 85.7\% on average and 46.6\% for defocus blur, while yie` | 46.6 | 46.6 | **46.8** | yes |
| 105 | I416 |  | yield, type | `On unseen corruption type it stayed below nominal, at 85.7\% on average and 46.6\% for defocus blur, while yie` | 64.7 | 64.7 | **64.3** | yes |
| 105 | I416 |  | weighted yield, type | `On unseen corruption type it stayed below nominal, at 85.7\% on average and 46.6\% for defocus blur, while yie` | 23.9 | 23.9 | **24.0** | yes |
| 105 | I417 |  | Pearson r (both benchmarks pooled) | `was negatively correlated with realized coverage (Pearson $r = -0.36$ over 470 splits), so it can warn that th` | -0.36 | -0.36 | -0.36 | yes |
| 105 | I417 |  | number of splits (both benchmarks) | `was negatively correlated with realized coverage (Pearson $r = -0.36$ over 470 splits), so it can warn that th` | 470 | 470 | 470 | yes |
| 136 | I418 |  | smallest R2, above 0.99 | `On CIFAR-10-C the benefit predictor is very accurate ($R^2$ above 0.99 on scored cells)` | 0.9918 | 0.9918 | **0.9916** | yes |
| 140 | I424 |  | regret of always-freeze (points) | `Regret is in percentage points; always-freeze has regret 12.39, 13.13 and 14.05 for Tent, EATA and SAR.` | 12.39/13.13/14.05 | 12.39/13.13/14.05 | **12.41/13.14/14.05** | yes |
| 145 | I425 |  | R2 of the uninformative arms | `With permuted benefits or noise features the predictor has no skill ($R^2$ between $-0.19$ and $-0.16$)` | -0.19---0.16 | -0.19---0.16 | -0.19---0.16 | yes |
| 145 | I425 |  | radius, recorded (about 0.02) | `the calibrated radius widens from about 0.02 to about 0.28, and the gate abstains on about 97\% of cells` | 0.0140--0.0234 | 0.0140--0.0234 | **0.0140--0.0237** | yes |
| 145 | I425 |  | radius, uninformative (about 0.28) | `the calibrated radius widens from about 0.02 to about 0.28, and the gate abstains on about 97\% of cells` | 0.281--0.294 | 0.281--0.294 | **0.280--0.294** | yes |
| 145 | I425 |  | abstention (%), about 97 | `the calibrated radius widens from about 0.02 to about 0.28, and the gate abstains on about 97\% of cells` | 96.6--98.1 | 96.6--98.1 | **96.7--98.1** | yes |
| 145 | I425 |  | points below always-freeze | `so its regret is close to that of always-freeze (0.3--0.6 points lower)` | 0.3--0.6 | 0.3--0.6 | 0.3--0.6 | yes |
| 145 | I426 |  | inclusion (%), near 90 | `inclusion stays near 90\% and commitments nearly vanish. They do not vanish entirely.` | 90.1--91.2 | 90.1--91.2 | **90.0--91.4** | yes |
| 145 | I427 |  | ADAPT share (%), 2--3 | `The gate still issued \ADAPT{} on 2--3\% of cells, and 11--37\% of those decisions were wrong` | 1.9--3.4 | 1.9--3.4 | **1.9--3.3** | yes |
| 145 | I427 |  | wrong share of ADAPT (%) | `The gate still issued \ADAPT{} on 2--3\% of cells, and 11--37\% of those decisions were wrong` | 11--37 | 11--37 | **12--38** | yes |
| 145 | I427 |  | non-beneficial cells (%) | `against shares of non-beneficial cells of 33.4\%, 25.9\% and 10.4\% for Tent, EATA and SAR` | 33.4/25.9/10.4 | 33.4/25.9/10.4 | **33.3/25.7/10.4** | yes |
| 145 | I427 |  | statement | `These commitments are therefore no better than uninformed choices.` | S |  | statement | yes |
| 145 | I428 |  | radius growth (%) | `Adding eleven irrelevant columns to the real features changed little: the radius grew by 2--4\%` | 2--4 | 2--4 | **2--3** | yes |
| 145 | I428 |  | largest change of a mean A or F count | `counts changed by at most nine cells and mean abstentions rose by 7 to 14 of 2,160 (at most 24 cells in any co` | 9 | 9 | **16** | no |
| 145 | I428 |  | rise of mean abstentions | `counts changed by at most nine cells and mean abstentions rose by 7 to 14 of 2,160 (at most 24 cells in any co` | 7--14 | 7--14 | **2--16** | yes |
| 145 | I428 |  | largest change in a single seed | `counts changed by at most nine cells and mean abstentions rose by 7 to 14 of 2,160 (at most 24 cells in any co` | 24 | 24 | **22** | yes |
| 145 | I428 |  | Tent wrong decisions, recorded | `and Tent went from zero to one wrong decision in seven of the ten seeds` | 0 | 0 | **1** | no |
| 145 | I428 |  | Tent runs with one wrong decision | `and Tent went from zero to one wrong decision in seven of the ten seeds` | 7 | 7 | **3** | no |
| 145 | I429 |  | statement | `The zero for Tent belongs to the reported fold assignment (Section~\ref{sec:fur-stability}).` | S |  | statement | no |
| 158 | I430 |  | statement or constant of the design | `Calibration did not transfer across severity on either benchmark (Table~\ref{tab:fur-severity}).` | S |  |  | yes |
| 158 | I431 |  | number | `(Table~\ref{tab:fur-severity}). Pooled inclusion on CIFAR-10-C was 51.6\%, 42.2\% and 10.5\% for Tent, EATA an` | was 51.6\%, 42.2\% and 10.5\% for | was 51.6\%, 42.2\% and 10.5\% for | **was 51.7\%, 46.2\% and 9.0\% for** | yes |
| 158 | I431 |  | number | `than with corruption types held out (60.7\%, 54.4\% and 50.5\% in the stored run of Table~\ref{tab:add-family}` | (60.7\%, 54.4\% and 50.5\% in | (60.7\%, 54.4\% and 50.5\% in | **(61.5\%, 53.8\% and 48.8\% in** | yes |
| 158 | I432 |  | number | `out, the models under-predicted the benefit by about 0.20 and inclusion fell to 4--12\%, but the` | about 0.20 and | about 0.20 and | about 0.20 and | yes |
| 158 | I432 |  | number | `the benefit by about 0.20 and inclusion fell to 4--12\%, but the sign was usually still` | fell to 4--12\% | fell to 4--12\% | fell to 4--12\% | yes |
| 158 | I432 |  | number | `sign was usually still right, and four decisions were wrong. When severity 1 was held out,` | four decisions were wrong | four decisions were wrong | **six decisions were wrong** | no |
| 158 | I433 |  | number | `all 1,080 severity-1 cells, and 224 of them (20.7\%, 95\% interval 15.9--25.6\%) were not beneficial. The` | and 224 of them (20.7\%, 95\% interval 15.9--25.6\%) | and 224 of them (20.7\%, 95\% interval 15.9--25.6\%) | and 224 of them (20.7\%, 95\% interval 15.9--25.6\%) | yes |
| 158 | I434 |  | statement or constant of the design | `beneficial. The gate did not abstain once. On` | S |  |  | yes |
| 160 | I435 |  | number | `other splits, pooled CIFAR-10-C inclusion was 44.3--52.8\%, 21.3--46.2\% and 3.7--9.1\% for Tent, EATA and SAR` | was 44.3--52.8\%, 21.3--46.2\% and 3.7--9.1\% for | was 44.3--52.8\%, 21.3--46.2\% and 3.7--9.1\% for | **was 45.8--53.4\%, 26.3--49.0\% and 3.8--9.1\% for** | yes |
| 160 | I435 |  | number | `Tent, EATA and SAR, so the tabulated 10.5\% for SAR lies above all 30. SAR adapted` | tabulated 10.5\% for SAR | tabulated 10.5\% for SAR | **tabulated 9.0\% for SAR** | no |
| 160 | I436 |  | number | `time, EATA made 169--551 false adaptations at severity 1 in six of the 30, and Tent` | made 169--551 false adaptations at severity 1 in six of the 30 | made 169--551 false adaptations at severity 1 in six of the 30 | **made 168--495 false adaptations at severity 1 in three of the 30** | no |
| 160 | I436 |  | number | `in six of the 30, and Tent made 1--25 wrong decisions at severity 5. With the` | made 1--25 wrong | made 1--25 wrong | **made 1--32 wrong** | yes |
| 160 | I436 |  | statement or constant of the design | `SAR adapted on all severity-1 cells every time, EATA made 169--551 false adaptations at severity 1` | S |  |  | yes |
| 160 | I437 |  | statement or constant of the design | `With the pinned library versions the CIFAR-10-C action and error counts of Table~\ref{tab:fur-severity} are un` | S |  |  | no |
| 162 | I438 |  | number | `SAR's 10.5\% is the lowest pooled inclusion of KGA intervals in the stored runs of this` | SAR's 10.5\% is | SAR's 10.5\% is | **SAR's 9.0\% is** | yes |
| 162 | I439 |  | number | `severity-1 SAR cells the mean benefit is small (0.016), and one decision in five was wrong.` | small (0.016) | small (0.016) | small (0.016) | yes |
| 162 | I440 |  | statement or constant of the design | `Section~\ref{sec:fur-heldout-more} tests whether development cells of the missing severity from other corrupti` | S |  |  | yes |
| 166 | I441 |  | statement or constant of the design | `is applied here to every factor of the two grids:` | S |  |  | yes |
| 170 | I442 |  | statement or constant of the design | `\caption{KGA with one level of each CIFAR-10-C factor held out (2,160 cells per candidate, pooled over` | S |  |  | yes |
| 170 | I443 |  | statement or constant of the design | `Brackets are 95\% percentile intervals from 2,000 resamples of condition groups with fitted models and radii` | S |  |  | yes |
| 170 | I444 |  | statement or constant of the design | `Inclusion over splits is the lowest and highest value over 30 other development splits.` | S |  |  | yes |
| 170 | I445 |  | number | `the corruption type held out is 49.5\% here and 50.5\% in the stored Linux run of` | is 49.5\% here and 50.5\% in | is 49.5\% here and 50.5\% in | **is 49.2\% here and 48.8\% in** | no |
| 182 | I446 |  | statement or constant of the design | `The corruption-type rows reproduce the stored Linux run of Table~\ref{tab:add-family} exactly for Tent and up ` | S |  |  | no |
| 182 | I447 |  | number | `Gaussian noise most, where inclusion is 20.8\% here and 26.7\% there. The boosted trees leave ties` | 20.8\% here and 26.7\% there | 20.8\% here and 26.7\% there | **20.8\% here and 20.8\% there** | no |
| 182 | I448 |  | number | `break these ties the value ranged from 17.2\% to 42.5\%; it is far below 90\% in` | from 17.2\% to 42.5\% | from 17.2\% to 42.5\% | **from 16.9\% to 49.2\%** | yes |
| 184 | I449 |  | number | `On CIFAR-10-C, inclusion was 88.4--90.9\% when the stream seed, replicate or class-balance protocol was new, w` | was 88.4--90.9\% when | was 88.4--90.9\% when | **was 88.1--91.1\% when** | yes |
| 184 | I450 |  | number | `(Table~\ref{tab:fur-factors-cifar}). For a new batch regime it was 86.1--91.4\%, but with the large-batch leve` | was 86.1--91.4\%, but | was 86.1--91.4\%, but | **was 86.9--91.2\%, but** | yes |
| 184 | I450 |  | number | `level held out it was 76.2\% for Tent and 71.1\% for EATA. It was far below` | was 76.2\% for Tent and 71.1\% for EATA | was 76.2\% for Tent and 71.1\% for EATA | **was 73.9\% for Tent and 70.7\% for EATA** | yes |
| 184 | I451 |  | number | `new adaptation strength for Tent (38.9\%) and EATA (66.2\%) but not SAR (89.0\%). Wrong decisions were` | Tent (38.9\%) and EATA (66.2\%) but not SAR (89.0\%) | Tent (38.9\%) and EATA (66.2\%) but not SAR (89.0\%) | **Tent (35.1\%) and EATA (67.0\%) but not SAR (89.3\%)** | yes |
| 184 | I452 |  | statement or constant of the design | `Wrong decisions were concentrated in a few levels and did not follow inclusion.` | S |  |  | yes |
| 184 | I453 |  | number | `out, SAR adapted on all 1,080 cells and 224 were wrong. With aggressive updates held out,` | cells and 224 were wrong | cells and 224 were wrong | cells and 224 were wrong | yes |
| 184 | I454 |  | number | `With aggressive updates held out, Tent had 7.6\% inclusion and 109 wrong decisions in 675 commitments.` | had 7.6\% inclusion and 109 wrong decisions in 675 commitments | had 7.6\% inclusion and 109 wrong decisions in 675 commitments | **had 6.9\% inclusion and 101 wrong decisions in 668 commitments** | yes |
| 188 | I455 |  | number | `EATA with aggressive updates held out (61--234 and 6--65 over splits); EATA with severity 1 held` | (61--234 and 6--65 over splits) | (61--234 and 6--65 over splits) | **(60--232 and 8--52 over splits)** | yes |
| 188 | I455 |  | number | `wrong decision in the stored split and up to 551); Tent with severity 5 held out` | up to 551) | up to 551) | **up to 495)** | yes |
| 188 | I455 |  | number | `551); Tent with severity 5 held out (4 and 1--25); and every single-level ImageNet-C result. One` | (4 and 1--25) | (4 and 1--25) | **(5 and 1--32)** | yes |
| 192 | I456 |  | statement | `repeats the canonical pipeline on all six grid panels under 100 (CIFAR-10-C) or 400 (ImageNet-C) other assignm` | S |  |  | yes |
| 196 | I458 |  | tabulated SAR inclusion (%) | `It used other library versions, and its SAR inclusion (89.5\%) lies just below the ten-seed range.` | 89.5 | 89.5 | **89.9** | no |
| 196 | I458 |  | SAR inclusion over ten seeds (%) | `It used other library versions, and its SAR inclusion (89.5\%) lies just below the ten-seed range.` | 90.1 to 90.6 | 90.1 to 90.6 | **89.8 to 90.6** (held) | no |
| 203 | I459 |  | statement | `\caption{The six grid panels under other fold assignments of the canonical pipeline.` | S |  |  | yes |
| 203 | I460 |  | number 1 of 1 in the sentence | `10,000 resamples of whole conditions pooled over stream seeds (432 on CIFAR-10-C, 27 on ImageNet-C), and of th` | 432 | 432 | 432 | yes |
| 208 | I461 |  | most wrong decisions in a run | `no run had more than two wrong decisions in 2,160, and the order of KGA's regret against the fixed policies ne` | 2 | 2 | **4** (held) | no |
| 208 | I461 |  | order against fixed policies constant | `no run had more than two wrong decisions in 2,160, and the order of KGA's regret against the fixed policies ne` | True | True | True (held) | yes |
| 208 | I462 |  | statement | `On CIFAR-10-C, KGA had lower regret than both fixed policies in all 100 assignments for Tent and EATA, and hig` | S |  |  | yes |
| 208 | I463 |  | statement | `The averaged difference from always-adapt excludes zero under both resampling units for Tent (in favour of KGA` | S |  |  | yes |
| 208 | I464 |  | statement | `For EATA it excludes zero over conditions but not over the six corruption types.` | S |  |  | yes |
| 208 | I465 |  | statement | `A Student $t$ interval over the six types also excludes zero for Tent but not for SAR (Section~\ref{sec:fur-fe` | S |  |  | yes |
| 208 | I466 |  | statement | `The point rule had lower mean regret and more false adaptations than KGA on all six panels.` | S |  |  | yes |
| 210 | I467 |  | statement | `The absence of false adaptations is a property of single assignments and not of a panel.` | S |  |  | yes |
| 210 | I468 |  | number 1 of 9 in the sentence | `On CIFAR-10-C, KGA made 0 to 3 false adaptations for Tent (none in 71\% of assignments), 0 to 1 for EATA (92\%` | 0 | 0 | 0 | yes |
| 210 | I468 |  | number 2 of 9 in the sentence | `On CIFAR-10-C, KGA made 0 to 3 false adaptations for Tent (none in 71\% of assignments), 0 to 1 for EATA (92\%` | 3 | 3 | 3 | yes |
| 210 | I468 |  | number 3 of 9 in the sentence | `On CIFAR-10-C, KGA made 0 to 3 false adaptations for Tent (none in 71\% of assignments), 0 to 1 for EATA (92\%` | 71 | 71 | 71 | yes |
| 210 | I468 |  | number 4 of 9 in the sentence | `On CIFAR-10-C, KGA made 0 to 3 false adaptations for Tent (none in 71\% of assignments), 0 to 1 for EATA (92\%` | 0 | 0 | 0 | yes |
| 210 | I468 |  | number 5 of 9 in the sentence | `On CIFAR-10-C, KGA made 0 to 3 false adaptations for Tent (none in 71\% of assignments), 0 to 1 for EATA (92\%` | 1 | 1 | **2** | yes |
| 210 | I468 |  | number 6 of 9 in the sentence | `On CIFAR-10-C, KGA made 0 to 3 false adaptations for Tent (none in 71\% of assignments), 0 to 1 for EATA (92\%` | 92 | 92 | **66** | yes |
| 210 | I468 |  | number 7 of 9 in the sentence | `On CIFAR-10-C, KGA made 0 to 3 false adaptations for Tent (none in 71\% of assignments), 0 to 1 for EATA (92\%` | 0 | 0 | 0 | yes |
| 210 | I468 |  | number 8 of 9 in the sentence | `On CIFAR-10-C, KGA made 0 to 3 false adaptations for Tent (none in 71\% of assignments), 0 to 1 for EATA (92\%` | 1 | 1 | **2** | yes |
| 210 | I468 |  | number 9 of 9 in the sentence | `On CIFAR-10-C, KGA made 0 to 3 false adaptations for Tent (none in 71\% of assignments), 0 to 1 for EATA (92\%` | 85 | 85 | **88** | yes |
| 210 | I469 |  | number 1 of 1 in the sentence | `Mean inclusion was 90.4\% on all three CIFAR-10-C panels, that is, about 90\% and not at least 90\%.` | 90.4 | 90.4 | 90.4 | yes |
| 216 | I470 |  | statement or constant of the design | `The failures of Section~\ref{sec:fur-factors} for a new corruption type, a new severity and, for Tent and` | S |  |  | yes |
| 216 | I471 |  | number | `wrong decisions, pooled over levels, were 1--33, 0--6 and 0--2 for Tent, EATA and SAR with` | were 1--33, 0--6 and 0--2 for | were 1--33, 0--6 and 0--2 for | **were 1--37, 0--8 and 0--2 for** | yes |
| 216 | I471 |  | number | `the corruption type held out, 1--26, 0--554 and 224 in every split with severity held out,` | 1--26, 0--554 and 224 in every split | 1--26, 0--554 and 224 in every split | **1--32, 1--499 and 224 in every split** | yes |
| 216 | I471 |  | number | `every split with severity held out, and 61--234, 6--65 and 0--4 with adaptation strength held out.` | 61--234, 6--65 and 0--4 with adaptation | 61--234, 6--65 and 0--4 with adaptation | **60--232, 8--52 and 0--3 with adaptation** | yes |
| 218 | I472 |  | number 1 of 3 in the sentence | `with scikit-learn 1.9.0, used for the other assignments, four of the six panels differ in a few actions (at mo` | four | four | four | yes |
| 218 | I472 |  | number 2 of 3 in the sentence | `with scikit-learn 1.9.0, used for the other assignments, four of the six panels differ in a few actions (at mo` | 13 | 13 | **8** | yes |
| 218 | I472 |  | number 3 of 3 in the sentence | `with scikit-learn 1.9.0, used for the other assignments, four of the six panels differ in a few actions (at mo` | 4 | 4 | 4 | yes |
| 218 | I472 |  | statement | `used for the other assignments, four of the six panels differ in a few actions` | S |  |  | yes |

### supp/suppN2.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 4 | I473 |  | statement | `were applied to the stored records of the other five grid panels` | S |  |  | yes |
| 8 | I475, I476 |  | interval ends printed as 0.000 in Table S58 | `with actions and thresholds held fixed; an end printed as 0.000 does not exclude zero.` | S |  | true: ends printed 0.000 without sign: 2 | yes |
| 8 | I478 |  | number 1 of 4 in the sentence | `over 100 other assignments it made 0 to 3 false adaptations for Tent and 0 to 1 for EATA and for SAR (Table~S5` | 0 | 0 | 0 | yes |
| 8 | I478 |  | number 2 of 4 in the sentence | `over 100 other assignments it made 0 to 3 false adaptations for Tent and 0 to 1 for EATA and for SAR (Table~S5` | 3 | 3 | 3 | yes |
| 8 | I478 |  | number 3 of 4 in the sentence | `over 100 other assignments it made 0 to 3 false adaptations for Tent and 0 to 1 for EATA and for SAR (Table~S5` | 0 | 0 | 0 | yes |
| 8 | I478 |  | number 4 of 4 in the sentence | `over 100 other assignments it made 0 to 3 false adaptations for Tent and 0 to 1 for EATA and for SAR (Table~S5` | 1 | 1 | **2** | yes |
| 20 | I479 |  | KGA below the four gates | `On CIFAR-10-C KGA had lower regret than each of the four external gates for all three candidates` | S |  | true: Tent 0.181 against 0.791/0.806/12.409/0.385; EATA 0.171 against 0.268/0.301/13.138/0.207; SAR 0.164 against 0.382/0.571/10.559/0.869 | yes |
| 20 | I480 |  | Tent, closest gate | `excludes zero for Tent (ATC-style, 0.35 against 0.18 points; difference 0.17, interval 0.01 to 0.35)` | 0.35 against 0.18; 0.17 [0.01, 0.35]; closest atc | 0.35 against 0.18; 0.17 [0.01, 0.35]; closest atc | **0.39 against 0.18; 0.20 [0.06, 0.40]; closest atc** | yes |
| 20 | I480 |  | SAR, closest gate | `and barely for SAR (confidence, 0.38 against 0.17; lower end 0.008)` | 0.38 against 0.17; lower end 0.008; closest conf | 0.38 against 0.17; lower end 0.008; closest conf | **0.38 against 0.16; lower end 0.008; closest conf** | yes |
| 20 | I480 |  | EATA, closest gate | `and includes zero for EATA (ATC-style, 0.20 against 0.16)` | 0.20 against 0.16; includes zero; closest atc | 0.20 against 0.16; includes zero; closest atc | **0.21 against 0.17; includes zero; closest atc** | yes |
| 20 | I480 |  | t interval against the closest gate | `a Student $t$ interval over the six types includes zero in all three cases` | S |  | true: [-0.044, +0.453], [-0.102, +0.175], [-0.152, +0.588] | yes |
| 20 | I481 |  | false ADAPT, Tent | `ATC-style gates made 541, 537 and 240 false adaptations for Tent and 243, 240 and 113 for EATA, where KGA made` | 541, 537 and 240 | 541, 537 and 240 | **540, 536 and 238** | yes |
| 20 | I481 |  | false ADAPT, EATA | `ATC-style gates made 541, 537 and 240 false adaptations for Tent and 243, 240 and 113 for EATA, where KGA made` | 243, 240 and 113 | 243, 240 and 113 | **244, 242 and 121** | yes |
| 20 | I481 |  | SAR: false ADAPT and always-adapt | `for SAR they made none and KGA one, they lost by freezing helpful updates, and always-adapt had lower regret t` | S |  | true: gates 0, 0 and 0, KGA 1; always-adapt 0.034, KGA 0.164 | yes |
| 20 | I482 |  | CIFAR-10-C: bootstrap excludes zero, t includes it | `the point rule had lower regret than KGA on all six panels, with a bootstrap interval that includes zero only ` | S |  | true: Tent -0.143, bootstrap [-0.309, -0.013], t [-0.359, +0.074]; EATA -0.144, bootstrap [-0.345, -0.018], t [-0.398, +0.110]; SAR -0.135, bootstrap [-0.275, - | yes |
| 20 | I482 |  | false ADAPT, point rule against KGA | `and more false adaptations: 88, 70 and 142 against 0, 0 and 1 on CIFAR-10-C` | 88, 70 and 142 against 0, 0 and 1 | 88, 70 and 142 against 0, 0 and 1 | **90, 67 and 137 against 0, 0 and 1** | yes |
| 20 | I483 |  | tuned balance-drop threshold: regret | `also had lower regret than KGA for all three CIFAR-10-C candidates (0.05, 0.03 and 0.03 points)` | 0.05, 0.03 and 0.03 | 0.05, 0.03 and 0.03 | **0.06, 0.03 and 0.03** | yes |
| 20 | I483 |  | tuned balance-drop threshold: false ADAPT | `at the cost of 77, 70 and 106 false adaptations` | 77, 70 and 106 | 77, 70 and 106 | **78, 68 and 106** | yes |
| 20 | I483 |  | Tent: the other tuned thresholds are above KGA | `thresholds on confidence, entropy and KL divergence tuned in the same way did not for Tent` | S |  | true: 0.993/1.111/0.794 against 0.181 | yes |
| 22 | I484 |  | ADAPT count of the drift gate | `The drift gate never adapts on CIFAR-10-C Tent and EATA or on ImageNet-C Tent` | S |  | true: 0 and 0 | yes |
| 22 | I485 |  | KGA under D3 against ATC-style gate | `with the radius taken from held-out types its regret is above that of the ATC-style gate for all three CIFAR-1` | S |  | true: Tent 0.667 against 0.385, EATA 0.793 against 0.207, SAR 1.219 against 0.869 | yes |
| 24 | I489 |  | k, ADAPT decisions of KGA | `On the three CIFAR-10-C panels ($k = 1{,}094$, 1,207 and 1,430 for Tent, EATA and SAR)` | 1,094, 1,207 and 1,430 | 1,094, 1,207 and 1,430 | **1,094, 1,199 and 1,432** | yes |
| 24 | I489 |  | gates at KGA's exposure, regret (false ADAPT) | `none of the four gates had lower regret or fewer false adaptations than KGA. Among these` | S |  | true: Tent KGA 0.181 (0), conf 1.424 (159), ent 1.748 (179), drift 12.612 (642), atc 0.506 (80); EATA KGA 0.171 (0), conf 0.470 (77), ent 0.523 (91), drift 12.7 | yes |
| 24 | I490 |  | which regret gaps are resolved | `only those to the drift gate on CIFAR-10-C exclude zero under both a bootstrap and a $t$ interval` | S |  | true: resolved: Tent drift +12.432, EATA drift +12.598, SAR drift +11.636; nearest other: Tent confidence t [-0.289, +2.776]; Tent entropy t [-0.374, +3.508]; T | yes |
| 24 | I491 |  | benefit rises with KL divergence | `the drift gate adapts where the KL divergence is low, whereas the benefit rises with it on these panels.` | S |  | true: Spearman correlation of benefit and KL divergence 0.82, 0.89, 0.98 | yes |
| 45 | I492 |  | number 1 of 4 in the sentence | `on a second grid with 15 corruption types (1,350 cells per candidate; learning rate 0.004, 50 steps, batch siz` | 1,350 | 1,350 | 1,350 | yes |
| 45 | I492 |  | number 2 of 4 in the sentence | `on a second grid with 15 corruption types (1,350 cells per candidate; learning rate 0.004, 50 steps, batch siz` | 0.004 | 0.004 | 0.004 | yes |
| 45 | I492 |  | number 3 of 4 in the sentence | `on a second grid with 15 corruption types (1,350 cells per candidate; learning rate 0.004, 50 steps, batch siz` | 50 | 50 | 50 | yes |
| 45 | I492 |  | number 4 of 4 in the sentence | `on a second grid with 15 corruption types (1,350 cells per candidate; learning rate 0.004, 50 steps, batch siz` | 16 | 16 | 16 | yes |
| 45 | I493 |  | number 1 of 4 in the sentence | `whose inclusion was 50.5--60.7\% (Table~12 of the main text): here the other types' cells are divided per stre` | 50.5--60.7 | 50.5--60.7 | **48.8--61.5** | yes |
| 45 | I493 |  | number 2 of 4 in the sentence | `whose inclusion was 50.5--60.7\% (Table~12 of the main text): here the other types' cells are divided per stre` | 65.4 | 65.4 | **65.0** | yes |
| 45 | I493 |  | number 3 of 4 in the sentence | `whose inclusion was 50.5--60.7\% (Table~12 of the main text): here the other types' cells are divided per stre` | 59.3 | 59.3 | **61.1** | yes |
| 45 | I493 |  | number 4 of 4 in the sentence | `whose inclusion was 50.5--60.7\% (Table~12 of the main text): here the other types' cells are divided per stre` | 50.8 | 50.8 | **50.2** | yes |
| 58 | I494 |  | statement | `\caption{Unseen corruption types on the 15-type CIFAR-10-C grid.` | S |  |  | yes |
| 58 | I495 |  | statement | `signs as in Table~\ref{tab:fur-type-six}; intervals resample the 15 corruption types.` | S |  |  | yes |
| 58 | I496 |  | statement | `The grid comes from an exploratory campaign, and its SAR configuration is not the reference one (Section~\ref{` | S |  |  | yes |
| 63 | I497 |  | number 1 of 5 in the sentence | `On the six-type grid D3 gave a pooled inclusion of 88.1\%, 88.1\% and 91.7\% for Tent, EATA and SAR, but 50--1` | 88.1 | 88.1 | **87.9** | no |
| 63 | I497 |  | number 2 of 5 in the sentence | `On the six-type grid D3 gave a pooled inclusion of 88.1\%, 88.1\% and 91.7\% for Tent, EATA and SAR, but 50--1` | 88.1 | 88.1 | 88.1 | no |
| 63 | I497 |  | number 3 of 5 in the sentence | `On the six-type grid D3 gave a pooled inclusion of 88.1\%, 88.1\% and 91.7\% for Tent, EATA and SAR, but 50--1` | 91.7 | 91.7 | 91.7 | no |
| 63 | I497 |  | number 4 of 5 in the sentence | `On the six-type grid D3 gave a pooled inclusion of 88.1\%, 88.1\% and 91.7\% for Tent, EATA and SAR, but 50--1` | 50--100 | 50--100 | 50--100 | no |
| 63 | I497 |  | number 5 of 5 in the sentence | `On the six-type grid D3 gave a pooled inclusion of 88.1\%, 88.1\% and 91.7\% for Tent, EATA and SAR, but 50--1` | 9 | 9 | **4** | no |
| 63 | I498 |  | number 1 of 11 in the sentence | `The cost was regret: 0.58, 0.85 and 1.35 points against 0.18, 0.16 and 0.17 under D1, which is below always-ad` | 0.58 | 0.58 | **0.67** | no |
| 63 | I498 |  | number 2 of 11 in the sentence | `The cost was regret: 0.58, 0.85 and 1.35 points against 0.18, 0.16 and 0.17 under D1, which is below always-ad` | 0.85 | 0.85 | **0.79** | no |
| 63 | I498 |  | number 3 of 11 in the sentence | `The cost was regret: 0.58, 0.85 and 1.35 points against 0.18, 0.16 and 0.17 under D1, which is below always-ad` | 1.35 | 1.35 | **1.22** | no |
| 63 | I498 |  | number 4 of 11 in the sentence | `The cost was regret: 0.58, 0.85 and 1.35 points against 0.18, 0.16 and 0.17 under D1, which is below always-ad` | 0.18 | 0.18 | 0.18 | no |
| 63 | I498 |  | number 5 of 11 in the sentence | `The cost was regret: 0.58, 0.85 and 1.35 points against 0.18, 0.16 and 0.17 under D1, which is below always-ad` | 0.16 | 0.16 | **0.17** | no |
| 63 | I498 |  | number 6 of 11 in the sentence | `The cost was regret: 0.58, 0.85 and 1.35 points against 0.18, 0.16 and 0.17 under D1, which is below always-ad` | 0.17 | 0.17 | **0.16** | no |
| 63 | I498 |  | number 7 of 11 in the sentence | `The cost was regret: 0.58, 0.85 and 1.35 points against 0.18, 0.16 and 0.17 under D1, which is below always-ad` | 0.22 | 0.22 | **0.12** | no |
| 63 | I498 |  | number 8 of 11 in the sentence | `The cost was regret: 0.58, 0.85 and 1.35 points against 0.18, 0.16 and 0.17 under D1, which is below always-ad` | $-0.74$ | $-0.74$ | **$-0.80$** | no |
| 63 | I498 |  | number 9 of 11 in the sentence | `The cost was regret: 0.58, 0.85 and 1.35 points against 0.18, 0.16 and 0.17 under D1, which is below always-ad` | $0.95$ | $0.95$ | **$0.82$** | no |
| 63 | I498 |  | number 10 of 11 in the sentence | `The cost was regret: 0.58, 0.85 and 1.35 points against 0.18, 0.16 and 0.17 under D1, which is below always-ad` | 0.53 | 0.53 | **0.47** | no |
| 63 | I498 |  | number 11 of 11 in the sentence | `The cost was regret: 0.58, 0.85 and 1.35 points against 0.18, 0.16 and 0.17 under D1, which is below always-ad` | 1.31 | 1.31 | **1.19** | no |
| 63 | I499 |  | number 1 of 13 in the sentence | `On the 15-type grid pooled inclusion under D3 was 89.9\%, 89.9\% and 90.7\% (34--100\% by type), with no false` | 89.9 | 89.9 | **90.0** | no |
| 63 | I499 |  | number 2 of 13 in the sentence | `On the 15-type grid pooled inclusion under D3 was 89.9\%, 89.9\% and 90.7\% (34--100\% by type), with no false` | 89.9 | 89.9 | **90.0** | no |
| 63 | I499 |  | number 3 of 13 in the sentence | `On the 15-type grid pooled inclusion under D3 was 89.9\%, 89.9\% and 90.7\% (34--100\% by type), with no false` | 90.7 | 90.7 | **89.3** | no |
| 63 | I499 |  | number 4 of 13 in the sentence | `On the 15-type grid pooled inclusion under D3 was 89.9\%, 89.9\% and 90.7\% (34--100\% by type), with no false` | 34--100 | 34--100 | **32--100** | no |
| 63 | I499 |  | number 5 of 13 in the sentence | `On the 15-type grid pooled inclusion under D3 was 89.9\%, 89.9\% and 90.7\% (34--100\% by type), with no false` | two | two | **no** | no |
| 63 | I499 |  | number 6 of 13 in the sentence | `On the 15-type grid pooled inclusion under D3 was 89.9\%, 89.9\% and 90.7\% (34--100\% by type), with no false` | 0.25 | 0.25 | **0.28** | no |
| 63 | I499 |  | number 7 of 13 in the sentence | `On the 15-type grid pooled inclusion under D3 was 89.9\%, 89.9\% and 90.7\% (34--100\% by type), with no false` | 1.14 | 1.14 | **1.02** | no |
| 63 | I499 |  | number 8 of 13 in the sentence | `On the 15-type grid pooled inclusion under D3 was 89.9\%, 89.9\% and 90.7\% (34--100\% by type), with no false` | 8.39 | 8.39 | **8.62** | no |
| 63 | I499 |  | number 9 of 13 in the sentence | `On the 15-type grid pooled inclusion under D3 was 89.9\%, 89.9\% and 90.7\% (34--100\% by type), with no false` | 0.27 | 0.27 | **0.85** | no |
| 63 | I499 |  | number 10 of 13 in the sentence | `On the 15-type grid pooled inclusion under D3 was 89.9\%, 89.9\% and 90.7\% (34--100\% by type), with no false` | 19.35 | 19.35 | **0.02** | no |
| 63 | I499 |  | number 11 of 13 in the sentence | `On the 15-type grid pooled inclusion under D3 was 89.9\%, 89.9\% and 90.7\% (34--100\% by type), with no false` | 0.96 | 0.96 | **12.40** | no |
| 63 | I499 |  | number 12 of 13 in the sentence | `On the 15-type grid pooled inclusion under D3 was 89.9\%, 89.9\% and 90.7\% (34--100\% by type), with no false` | 6 | 6 | **14** | no |
| 63 | I499 |  | number 13 of 13 in the sentence | `On the 15-type grid pooled inclusion under D3 was 89.9\%, 89.9\% and 90.7\% (34--100\% by type), with no false` | 0.21 | 0.21 | **0.23** | no |
| 63 | I500 |  | statement | `KGA under D3 had higher regret than the ATC-style gate for all three candidates (the bootstrap interval includ` | S |  |  | no |
| 63 | I501 |  | statement | `On the 15-type grid it had higher regret than those three gates for EATA, with both kinds of interval excludin` | S |  |  | yes |
| 63 | I502 |  | statement | `For SAR it had lower regret than all four gates, but only the bootstrap interval against the drift gate, which` | S |  |  | no |
| 63 | I503 |  | statement | `For Tent it had lower regret than all four with every interval of both kinds excluding zero, but there the gat` | S |  |  | yes |
| 63 | I504 |  | number 1 of 1 in the sentence | `A tuned threshold on the drop in prediction balance had lower regret than KGA under D3 on five of the six pane` | five | five | **six** | no |
| 63 | I505 |  | number 1 of 8 in the sentence | `had lower regret than KGA, both fixed policies and each external gate on all six panels, with bootstrap interv` | 0.003 | 0.003 | **0.001** | no |
| 63 | I505 |  | number 2 of 8 in the sentence | `had lower regret than KGA, both fixed policies and each external gate on all six panels, with bootstrap interv` | 0.00002 | 0.00002 | 0.00002 | no |
| 63 | I505 |  | number 3 of 8 in the sentence | `had lower regret than KGA, both fixed policies and each external gate on all six panels, with bootstrap interv` | 102 | 102 | **117** | no |
| 63 | I505 |  | number 4 of 8 in the sentence | `had lower regret than KGA, both fixed policies and each external gate on all six panels, with bootstrap interv` | 64 | 64 | **69** | no |
| 63 | I505 |  | number 5 of 8 in the sentence | `had lower regret than KGA, both fixed policies and each external gate on all six panels, with bootstrap interv` | 137 | 137 | **147** | no |
| 63 | I505 |  | number 6 of 8 in the sentence | `had lower regret than KGA, both fixed policies and each external gate on all six panels, with bootstrap interv` | 42 | 42 | **52** | no |
| 63 | I505 |  | number 7 of 8 in the sentence | `had lower regret than KGA, both fixed policies and each external gate on all six panels, with bootstrap interv` | 38 | 38 | **35** | no |
| 63 | I505 |  | number 8 of 8 in the sentence | `had lower regret than KGA, both fixed policies and each external gate on all six panels, with bootstrap interv` | 11 | 11 | **48** | no |
| 63 | I506 |  | statement | `The $t$ intervals for the point rule exclude zero throughout for Tent and EATA on the 15-type grid.` | S |  |  | yes |
| 63 | I507 |  | statement | `Elsewhere they include zero against KGA for six-type Tent and EATA and 15-type SAR, against the ATC-style gate` | S |  |  | no |
| 65 | I508 |  | number 1 of 2 in the sentence | `its SAR configuration is not the reference one (layer 4 not frozen, learning rate 0.004) and 89\% of its SAR c` | 0.004 | 0.004 | 0.004 | no |
| 65 | I508 |  | number 2 of 2 in the sentence | `its SAR configuration is not the reference one (layer 4 not frozen, learning rate 0.004) and 89\% of its SAR c` | 89 | 89 | **5** | no |
| 65 | I509 |  | statement | `Six or 15 types that are not a random sample give coarse intervals, and D3 also fits its final predictor on mo` | S |  |  | yes |
| 65 | I510 |  | statement | `breaks the false adaptations on both grids down by corruption type and sets them against the regret that the i` | S |  |  | yes |
| 85 | I514 |  | Tent, weight 20 | `the point rule's loss exceeds that of KGA with the scaled radius by 0.936 (interval 0.082 to 2.105)` | 0.936 (0.082 to 2.105) | 0.936 (0.082 to 2.105) | **0.905 (0.157 to 1.913)** | yes |
| 85 | I514 |  | EATA, SAR, weight 20 | `0.298 (0.089 to 0.606) and 0.577 (0.026 to 1.141) points for Tent, EATA and SAR` | 0.298 (0.089 to 0.606), 0.577 (0.026 to 1.141) | 0.298 (0.089 to 0.606), 0.577 (0.026 to 1.141) | **0.321 (0.123 to 0.556), 0.578 (0.028 to 1.142)** | yes |
| 85 | I514 |  | weight 5: no interval excludes zero | `At the primary harm weight of 5 every CIFAR-10-C interval of either kind for KGA against the point rule includ` | S |  | true: Tent constant +0.047, bootstrap [-0.192, +0.242], t [-0.269, +0.364]; Tent scaled +0.170, bootstrap [-0.040, +0.424], t [-0.170, +0.510]; EATA constant -0 | yes |
| 85 | I514 |  | constant radius, weight 20, bootstrap | `with the constant radius only the Tent interval excludes zero.` | S |  | FALSE: Tent +0.786, bootstrap [+0.045, +1.715], t [-0.448, +2.020]; EATA +0.259, bootstrap [+0.037, +0.520], t [-0.093, +0.611]; SAR +0.534, bootstrap [-0.069,  | no |
| 85 | I515 |  | t intervals, weight 20 | `The $t$ intervals over the six types include zero for all of these weight-20 differences` | S |  | FALSE: scaled: [-0.418, +2.228], [+0.001, +0.640], [-0.288, +1.445]; constant: [-0.448, +2.020], [-0.093, +0.611], [-0.386, +1.454] | no |
| 85 | I516 |  | break-even ranges | `The break-even weights on CIFAR-10-C were 2.3--7.5 in this study and 5.5--11.4 in the per-seed study` | 2.3--7.5; 5.5--11.4 | 2.3--7.5; 5.3--11.5* | **1.5--6.9; 5.6--12.4** | yes |
| 87 | I517 |  | tuned margin at weight 20: signs, and only SAR resolved by the bootstrap | `its loss was lower than that of KGA with the scaled radius for EATA and higher for Tent and SAR, by 0.014 poin` | S |  | true: tuned margin minus KGA scaled: Tent +0.134 [-0.050, +0.464]; EATA -0.009 [-0.021, +0.000]; SAR +0.015 [+0.001, +0.032] | yes |
| 87 | I517 |  | tuned margin minus KGA scaled, SAR, weight 20 | `its loss was lower than that of KGA with the scaled radius for EATA and higher for Tent and SAR, by 0.014 poin` | +0.014 | +0.014 | **+0.015** | yes |
| 96 | I519 |  | statement | `\caption{Percentile bootstrap and Student $t$ intervals over corruption types for the main CIFAR-10-C contrast` | S |  |  | yes |
| 96 | I520 |  | statement | `The $t$ interval is the mean of the $k$ type-level gaps $\pm\, t_{k-1,\,0.975}$ standard errors.` | S |  |  | yes |
| 96 | I521 |  | number 1 of 1 in the sentence | `used another bootstrap seed, and interval ends differ by up to 0.08. The last group` | 0.08 | 0.08 | 0.08 | yes |
| 96 | I522 |  | statement | `The last group is the scikit-learn 1.8.0 refit of Table~\ref{tab:fur-harm-weights}.` | S |  |  | yes |
| 101 | I523 |  | statement | `Both intervals exclude zero for KGA against always-freeze for all three candidates on the six-type grid, with ` | S |  |  | no |
| 101 | I524 |  | statement | `They also do so for Tent against always-adapt and the confidence and entropy gates with random cells, and for ` | S |  |  | no |
| 101 | I525 |  | statement | `The drift gate never adapts for Tent and EATA, so its rows there repeat always-freeze.` | S |  |  | yes |
| 101 | I526 |  | number 1 of 2 in the sentence | `Against KGA, both exclude zero for SAR relative to always-adapt on the six-type grid with the radius from held` | $-2.621$ | $-2.621$ | **$-2.545$** | no |
| 101 | I526 |  | number 2 of 2 in the sentence | `Against KGA, both exclude zero for SAR relative to always-adapt on the six-type grid with the radius from held` | $-0.002$ | $-0.002$ | **$0.174$** | no |
| 101 | I527 |  | statement | `Only the bootstrap interval excludes zero for Tent against the ATC-style gate and for SAR against every gate w` | S |  |  | no |
| 101 | I527 |  | statement | `the same holds for several contrasts against KGA, namely SAR relative to always-adapt and all three candidates` | S |  |  | no |
| 101 | I528 |  | statement | `Neither interval excludes zero for EATA against always-adapt or against the confidence, entropy and ATC-style ` | S |  |  | yes |
| 103 | I529 |  | statement | `A count of zero false adaptations also rests on few clusters.` | S |  |  | yes |
| 103 | I530 |  | statement | `In the stored fold assignment KGA made at least one false adaptation in none of the six corruption types for T` | S |  |  | yes |
| 103 | I531 |  | number 1 of 2 in the sentence | `is still compatible, at one-sided 95\% confidence, with up to 39.3\% of types having at least one (18.1\% for ` | 39.3 | 39.3 | 39.3 | yes |
| 103 | I531 |  | number 2 of 2 in the sentence | `is still compatible, at one-sided 95\% confidence, with up to 39.3\% of types having at least one (18.1\% for ` | 18.1 | 18.1 | 18.1 | yes |
| 103 | I532 |  | statement | `This bound does not apply to SAR in the stored assignment.` | S |  |  | yes |
| 111 | I533 |  | statement | `counts the false adaptations of the designs of Section~\ref{sec:fur-type-radius} by corruption type, with the ` | S |  |  | yes |
| 111 | I534 |  | number 1 of 6 in the sentence | `The point rule made a false adaptation on 4.72\%, 2.96\% and 6.34\% of all cells for Tent, EATA and SAR on the` | 4.72 | 4.72 | **5.42** | yes |
| 111 | I534 |  | number 2 of 6 in the sentence | `The point rule made a false adaptation on 4.72\%, 2.96\% and 6.34\% of all cells for Tent, EATA and SAR on the` | 2.96 | 2.96 | **3.19** | yes |
| 111 | I534 |  | number 3 of 6 in the sentence | `The point rule made a false adaptation on 4.72\%, 2.96\% and 6.34\% of all cells for Tent, EATA and SAR on the` | 6.34 | 6.34 | **6.81** | yes |
| 111 | I534 |  | number 4 of 6 in the sentence | `The point rule made a false adaptation on 4.72\%, 2.96\% and 6.34\% of all cells for Tent, EATA and SAR on the` | 3.11 | 3.11 | **3.85** | yes |
| 111 | I534 |  | number 5 of 6 in the sentence | `The point rule made a false adaptation on 4.72\%, 2.96\% and 6.34\% of all cells for Tent, EATA and SAR on the` | 2.81 | 2.81 | **2.59** | yes |
| 111 | I534 |  | number 6 of 6 in the sentence | `The point rule made a false adaptation on 4.72\%, 2.96\% and 6.34\% of all cells for Tent, EATA and SAR on the` | 0.81 | 0.81 | **3.56** | yes |
| 111 | I535 |  | number 1 of 2 in the sentence | `On its worst type the share was 5.6\% to 17.8\% of the cells of that type.` | 5.6 | 5.6 | **6.7** | yes |
| 111 | I535 |  | number 2 of 2 in the sentence | `On its worst type the share was 5.6\% to 17.8\% of the cells of that type.` | 17.8 | 17.8 | **21.1** | yes |
| 111 | I536 |  | statement | `KGA with the radius from held-out types made none on any type of either grid.` | S |  |  | yes |
| 111 | I537 |  | statement | `The direction holds by construction, because KGA then adapts on a subset of the cells on which the point rule ` | S |  |  | yes |
| 111 | I538 |  | statement | `Its $t$ interval over types excludes zero for Tent and EATA on both grids and includes zero for SAR on both.` | S |  |  | yes |
| 111 | I539 |  | statement | `The held-out-type radius is not what removes most false adaptations.` | S |  |  | yes |
| 111 | I540 |  | number 1 of 6 in the sentence | `KGA with the usual radius had already made only 3, 1 and 0 on the six-type grid and 0, 0 and 1 on the 15-type ` | 3 | 3 | **4** | yes |
| 111 | I540 |  | number 2 of 6 in the sentence | `KGA with the usual radius had already made only 3, 1 and 0 on the six-type grid and 0, 0 and 1 on the 15-type ` | 1 | 1 | 1 | yes |
| 111 | I540 |  | number 3 of 6 in the sentence | `KGA with the usual radius had already made only 3, 1 and 0 on the six-type grid and 0, 0 and 1 on the 15-type ` | 0 | 0 | 0 | yes |
| 111 | I540 |  | number 4 of 6 in the sentence | `KGA with the usual radius had already made only 3, 1 and 0 on the six-type grid and 0, 0 and 1 on the 15-type ` | 0 | 0 | 0 | yes |
| 111 | I540 |  | number 5 of 6 in the sentence | `KGA with the usual radius had already made only 3, 1 and 0 on the six-type grid and 0, 0 and 1 on the 15-type ` | 0 | 0 | **3** | yes |
| 111 | I540 |  | number 6 of 6 in the sentence | `KGA with the usual radius had already made only 3, 1 and 0 on the six-type grid and 0, 0 and 1 on the 15-type ` | 1 | 1 | **0** | yes |
| 111 | I541 |  | number 1 of 6 in the sentence | `The held-out-type radius mainly restores coverage, at a further regret of 0.36, 0.68 and 1.19 points (six type` | 0.36 | 0.36 | **0.45** | yes |
| 111 | I541 |  | number 2 of 6 in the sentence | `The held-out-type radius mainly restores coverage, at a further regret of 0.36, 0.68 and 1.19 points (six type` | 0.68 | 0.68 | **0.62** | yes |
| 111 | I541 |  | number 3 of 6 in the sentence | `The held-out-type radius mainly restores coverage, at a further regret of 0.36, 0.68 and 1.19 points (six type` | 1.19 | 1.19 | **1.06** | yes |
| 111 | I541 |  | number 4 of 6 in the sentence | `The held-out-type radius mainly restores coverage, at a further regret of 0.36, 0.68 and 1.19 points (six type` | 0.04 | 0.04 | **0.06** | yes |
| 111 | I541 |  | number 5 of 6 in the sentence | `The held-out-type radius mainly restores coverage, at a further regret of 0.36, 0.68 and 1.19 points (six type` | 0.23 | 0.23 | **0.20** | yes |
| 111 | I541 |  | number 6 of 6 in the sentence | `The held-out-type radius mainly restores coverage, at a further regret of 0.36, 0.68 and 1.19 points (six type` | 0.05 | 0.05 | **0.58** | yes |
| 113 | I542 |  | statement | `The interval did not lower regret.` | S |  |  | yes |
| 113 | I543 |  | number 1 of 2 in the sentence | `The point rule had lower regret than both KGA gates on all six panels, and its false adaptations were mostly s` | 0.31 to 0.69 | 0.31 to 0.69 | **0.31 to 0.66** | yes |
| 113 | I543 |  | number 2 of 2 in the sentence | `The point rule had lower regret than both KGA gates on all six panels, and its false adaptations were mostly s` | 0.52 to 3.40 | 0.52 to 3.40 | **0.35 to 1.04** | yes |
| 113 | I544 |  | number 1 of 3 in the sentence | `With the held-out-type radius the interval removed at most 0.034 points of harm and gave up 0.22 to 1.33 point` | 0.034 | 0.034 | **0.040** | yes |
| 113 | I544 |  | number 2 of 3 in the sentence | `With the held-out-type radius the interval removed at most 0.034 points of harm and gave up 0.22 to 1.33 point` | 0.22 to 1.33 | 0.22 to 1.33 | **0.25 to 1.21** | yes |
| 113 | I544 |  | number 3 of 3 in the sentence | `With the held-out-type radius the interval removed at most 0.034 points of harm and gave up 0.22 to 1.33 point` | 0.15 to 0.25 | 0.15 to 0.25 | **0.15 to 0.30** | yes |
| 113 | I545 |  | statement | `The $t$ interval of the regret difference between the point rule and KGA with the held-out-type radius exclude` | S |  |  | yes |
| 113 | I546 |  | statement | `It includes zero for Tent and EATA on the six-type grid and for SAR on the 15-type grid, and for SAR on the si` | S |  |  | no |
| 113 | I547 |  | number 1 of 7 in the sentence | `Always-adapt also had lower regret than KGA with the held-out-type radius for EATA (0.328 against 0.854 points` | 0.328 | 0.328 | **0.326** | no |
| 113 | I547 |  | number 2 of 7 in the sentence | `Always-adapt also had lower regret than KGA with the held-out-type radius for EATA (0.328 against 0.854 points` | 0.854 | 0.854 | **0.793** | no |
| 113 | I547 |  | number 3 of 7 in the sentence | `Always-adapt also had lower regret than KGA with the held-out-type radius for EATA (0.328 against 0.854 points` | 0.034 | 0.034 | 0.034 | no |
| 113 | I547 |  | number 4 of 7 in the sentence | `Always-adapt also had lower regret than KGA with the held-out-type radius for EATA (0.328 against 0.854 points` | 1.345 | 1.345 | **1.219** | no |
| 113 | I547 |  | number 5 of 7 in the sentence | `Always-adapt also had lower regret than KGA with the held-out-type radius for EATA (0.328 against 0.854 points` | 0.291 | 0.291 | **0.283** | no |
| 113 | I547 |  | number 6 of 7 in the sentence | `Always-adapt also had lower regret than KGA with the held-out-type radius for EATA (0.328 against 0.854 points` | 0.499 | 0.499 | **0.512** | no |
| 113 | I547 |  | number 7 of 7 in the sentence | `Always-adapt also had lower regret than KGA with the held-out-type radius for EATA (0.328 against 0.854 points` | 0.160 | 0.160 | **0.162** | no |
| 113 | I548 |  | statement | `The case for the interval is therefore about how often, and on which types, the gate adapts wrongly, and not a` | S |  |  | yes |
| 115 | I549 |  | statement | `The lower part of Table~\ref{tab:fur-interval-value} shows why the interval abstains so often.` | S |  |  | yes |
| 115 | I550 |  | number 1 of 6 in the sentence | `The point prediction had the wrong sign on 7.9\%, 6.7\% and 9.6\% of cells for Tent, EATA and SAR on the six-t` | 7.9 | 7.9 | **8.5** | no |
| 115 | I550 |  | number 2 of 6 in the sentence | `The point prediction had the wrong sign on 7.9\%, 6.7\% and 9.6\% of cells for Tent, EATA and SAR on the six-t` | 6.7 | 6.7 | **7.3** | no |
| 115 | I550 |  | number 3 of 6 in the sentence | `The point prediction had the wrong sign on 7.9\%, 6.7\% and 9.6\% of cells for Tent, EATA and SAR on the six-t` | 9.6 | 9.6 | **10.0** | no |
| 115 | I550 |  | number 4 of 6 in the sentence | `The point prediction had the wrong sign on 7.9\%, 6.7\% and 9.6\% of cells for Tent, EATA and SAR on the six-t` | 6.7 | 6.7 | 6.7 | no |
| 115 | I550 |  | number 5 of 6 in the sentence | `The point prediction had the wrong sign on 7.9\%, 6.7\% and 9.6\% of cells for Tent, EATA and SAR on the six-t` | 4.7 | 4.7 | **4.6** | no |
| 115 | I550 |  | number 6 of 6 in the sentence | `The point prediction had the wrong sign on 7.9\%, 6.7\% and 9.6\% of cells for Tent, EATA and SAR on the six-t` | 2.3 | 2.3 | **4.3** | no |
| 115 | I551 |  | statement | `KGA's interval must cover the size of the benefit and not only its sign.` | S |  |  | yes |
| 115 | I552 |  | number 1 of 3 in the sentence | `The share of wrong signs is known only after the fact, and on single types it reached 25.0\% (SAR, defocus blu` | 25.0 | 25.0 | **26.1** | yes |
| 115 | I552 |  | number 2 of 3 in the sentence | `The share of wrong signs is known only after the fact, and on single types it reached 25.0\% (SAR, defocus blu` | SAR | SAR | SAR | yes |
| 115 | I552 |  | number 3 of 3 in the sentence | `The share of wrong signs is known only after the fact, and on single types it reached 25.0\% (SAR, defocus blu` | defocus blur | defocus blur | defocus blur | yes |
| 117 | I553 |  | number 1 of 2 in the sentence | `is biased upwards and carries no interval; a type has 360 cells on the first grid and 90 on the second.` | 360 | 360 | 360 | yes |
| 117 | I553 |  | number 2 of 2 in the sentence | `is biased upwards and carries no interval; a type has 360 cells on the first grid and 90 on the second.` | 90 | 90 | 90 | yes |
| 117 | I554 |  | number 1 of 1 in the sentence | `single random divisions of the types into fitting and calibration types gave up to nine (Section~\ref{sec:fur-` | nine | nine | **four** | yes |
| 117 | I555 |  | number 1 of 1 in the sentence | `The held-out-type radius has no exact finite-sample guarantee, and its inclusion by type goes down to 34\%.` | 34 | 34 | **32** | yes |
| 117 | I556 |  | number 1 of 1 in the sentence | `its SAR configuration is not the reference one, and 89\% of its SAR cells do not benefit from adaptation.` | 89 | 89 | **5** | no |
| 121 | I557 |  | statement | `\caption{What the interval buys and what it costs, by corruption type, on the two CIFAR-10-C grids of Tables~\` | S |  |  | yes |
| 121 | I558 |  | number 1 of 2 in the sentence | `(2,160 and 1,350 cells per candidate; 360 and 90 cells per type).` | 2,160 | 2,160 | 2,160 | yes |
| 121 | I558 |  | number 2 of 2 in the sentence | `(2,160 and 1,350 cells per candidate; 360 and 90 cells per type).` | 1,350 | 1,350 | 1,350 | yes |
| 121 | I559 |  | statement | `with the usual radius (D2) the residuals come from types also used in fitting, and with the held-out-type radi` | S |  |  | yes |
| 121 | I560 |  | statement | `given as a count and as a percentage of all cells, and for the type with the largest percentage of its own cel` | S |  |  | yes |
| 121 | I561 |  | statement | `cells on which the point rule's prediction has the wrong sign (positive with $B \le 0$, or not positive with $` | S |  |  | yes |
| 121 | I562 |  | statement | `The worst type is chosen after seeing the outcomes, separately in each row, so its percentage is biased upward` | S |  |  | yes |
| 121 | I563 |  | statement | `adapts on a subset of its cells, so it cannot make more false adaptations; only the size of the reduction is e` | S |  |  | yes |
| 121 | I564 |  | number 1 of 6 in the sentence | `That reduction is 4.72, 2.96 and 6.34 points of cells (six types) and 3.11, 2.81 and 0.81 points (15 types) fo` | 4.72 | 4.72 | **5.42** | yes |
| 121 | I564 |  | number 2 of 6 in the sentence | `That reduction is 4.72, 2.96 and 6.34 points of cells (six types) and 3.11, 2.81 and 0.81 points (15 types) fo` | 2.96 | 2.96 | **3.19** | yes |
| 121 | I564 |  | number 3 of 6 in the sentence | `That reduction is 4.72, 2.96 and 6.34 points of cells (six types) and 3.11, 2.81 and 0.81 points (15 types) fo` | 6.34 | 6.34 | **6.81** | yes |
| 121 | I564 |  | number 4 of 6 in the sentence | `That reduction is 4.72, 2.96 and 6.34 points of cells (six types) and 3.11, 2.81 and 0.81 points (15 types) fo` | 3.11 | 3.11 | **3.85** | yes |
| 121 | I564 |  | number 5 of 6 in the sentence | `That reduction is 4.72, 2.96 and 6.34 points of cells (six types) and 3.11, 2.81 and 0.81 points (15 types) fo` | 2.81 | 2.81 | **2.59** | yes |
| 121 | I564 |  | number 6 of 6 in the sentence | `That reduction is 4.72, 2.96 and 6.34 points of cells (six types) and 3.11, 2.81 and 0.81 points (15 types) fo` | 0.81 | 0.81 | **3.56** | yes |
| 121 | I565 |  | statement | `The point rule has the lower regret on all six panels, but against KGA with the held-out-type radius the $t$ i` | S |  |  | no |
| 121 | I566 |  | statement | `Always adapt also has lower regret than KGA with the held-out-type radius for EATA on both grids and for SAR o` | S |  |  | no |
| 121 | I567 |  | statement | `No false adaptation on 6 or 15 types does not show a zero rate.` | S |  |  | yes |
| 121 | I568 |  | number 1 of 1 in the sentence | `Computed with scikit-learn 1.9.0, as Tables~\ref{tab:fur-type-six} and~\ref{tab:fur-type-fifteen}.` | 1.9.0 | 1.9.0 | 1.9.0 | yes |
| 121 | I569 |  | statement | `The 15-type grid is exploratory and its SAR configuration is not the reference one.` | S |  |  | yes |
| 128 | I570 |  | number | `inclusion in arm B rose from 75.0\% to 96.2\% for EATA and from 16.9\% to 83.3\%` | from 75.0\% to 96.2\% for EATA | from 75.0\% to 96.2\% for EATA | **from 83.1\% to 96.0\% for EATA** | yes |
| 128 | I570 |  | number | `to 96.2\% for EATA and from 16.9\% to 83.3\% for SAR; for Tent it was near` | from 16.9\% to 83.3\% for SAR | from 16.9\% to 83.3\% for SAR | **from 13.6\% to 83.5\% for SAR** | yes |
| 128 | I570 |  | number | `SAR; for Tent it was near nominal already (90.8\%). For SAR it stayed below 80\% in` | already (90.8\%) | already (90.8\%) | **already (91.9\%)** | yes |
| 128 | I571 |  | number | `SAR it stayed below 80\% in 10 of 20 splits, exactly those that score Gaussian noise,` | in 10 of 20 splits, exactly | in 10 of 20 splits, exactly | in 10 of 20 splits, exactly | yes |
| 128 | I571 |  | number | `score Gaussian noise, where inclusion was 11\% against 46\% in arm A. SAR's false adaptations fell` | was 11\% against 46\% in arm A | was 11\% against 46\% in arm A | **was 11\% against 61\% in arm A** | yes |
| 128 | I572 |  | number | `fell from 112 per split on average (3 to 221) to 0.25 (0 to 1). Only` | from 112 per split on average (3 to 221) to 0.25 (0 to 1) | from 112 per split on average (3 to 221) to 0.25 (0 to 1) | **from 112 per split on average (3 to 221) to 0.35 (0 to 2)** | yes |
| 128 | I573 |  | statement or constant of the design | `Only SAR shows such a reduction, since Tent and EATA made no false adaptation at severity` | S |  |  | yes |
| 128 | I574 |  | number | `had a price: the gate abstained on 350 of 540 cells on average, and SAR's mean` | on 350 of 540 | on 350 of 540 | **on 346 of 540** | yes |
| 128 | I574 |  | number | `average, and SAR's mean regret rose from 0.067 to 0.293 points, above that of always-adapt in` | from 0.067 to 0.293 points | from 0.067 to 0.293 points | **from 0.067 to 0.286 points** | yes |
| 128 | I574 |  | number | `0.293 points, above that of always-adapt in 16 of 20 splits. The point rule still adapted` | in 16 of 20 splits | in 16 of 20 splits | **in 17 of 20 splits** | yes |
| 128 | I575 |  | statement or constant of the design | `The point rule still adapted on every non-beneficial SAR cell, so the reduction comes from abstention` | S |  |  | yes |
| 130 | I576 |  | statement or constant of the design | `At severity 5 the repair failed. Mean inclusion` | S |  |  | yes |
| 130 | I577 |  | number | `repair failed. Mean inclusion rose to 30.4\%, 25.5\% and 12.7\% for Tent, EATA and SAR but` | to 30.4\%, 25.5\% and 12.7\% for | to 30.4\%, 25.5\% and 12.7\% for | **to 31.8\%, 24.5\% and 12.4\% for** | yes |
| 130 | I577 |  | number | `every split, and for SAR it fell in 6 of 20. Mean false adaptations rose from` | fell in 6 of 20 | fell in 6 of 20 | **fell in 5 of 20** | yes |
| 130 | I578 |  | number | `adaptations rose from 2.00 to 3.50 for Tent (the largest count from 4 to 21) and` | from 2.00 to 3.50 for Tent (the largest count from 4 to 21) | from 2.00 to 3.50 for Tent (the largest count from 4 to 21) | **from 2.50 to 5.10 for Tent (the largest count from 5 to 25)** | yes |
| 130 | I578 |  | number | `from 4 to 21) and from 0 to 0.25 for EATA, and mean regret rose from` | from 0 to 0.25 for EATA | from 0 to 0.25 for EATA | **from 0.5 to 0.65 for EATA** | yes |
| 130 | I578 |  | number | `mean regret rose from 0.026 to 0.032 points and from 0.019 to 0.042. SAR benefits on` | from 0.026 to 0.032 points and from 0.019 to 0.042 | from 0.026 to 0.032 points and from 0.019 to 0.042 | **from 0.027 to 0.033 points and from 0.015 to 0.055** | yes |
| 130 | I579 |  | statement or constant of the design | `SAR benefits on every cell of this severity, and every arm adapted on all of them.` | S |  |  | yes |
| 130 | I580 |  | statement or constant of the design | `Taking the radius from the scored severity alone (arm B2) is not a general improvement.` | S |  |  | yes |
| 130 | I581 |  | number | `B and brought back false adaptations for SAR, 12.85 on average and 221 in one split.` | SAR, 12.85 on average and 221 in one split | SAR, 12.85 on average and 221 in one split | **SAR, 12.90 on average and 221 in one split** | yes |
| 136 | I582 |  | statement or constant of the design | `\caption{A severity that calibration covers only through other corruption types (CIFAR-10-C, severities 1 and ` | S |  |  | yes |
| 136 | I583 |  | statement or constant of the design | `Three of the six types are cover types and the other three are scored, in all` | S |  |  | yes |
| 136 | I584 |  | statement or constant of the design | `Arm A is developed on all six types at the other severity (1,080 cells).` | S |  |  | yes |
| 136 | I585 |  | statement or constant of the design | `Arm B adds the 540 cells of the cover types at the scored severity.` | S |  |  | yes |
| 136 | I586 |  | number | `calibration cells of the scored severity (110--200 cells, in 11--20 groups of ten dependent cells). Entries` | (110--200 cells, in 11--20 groups | (110--200 cells, in 11--20 groups | (110--200 cells, in 11--20 groups | yes |
| 136 | I587 |  | statement or constant of the design | `Entries are the mean [minimum, maximum] over the 20 splits.` | S |  |  | yes |
| 136 | I588 |  | statement or constant of the design | `Inclusion is the percentage of scored cells whose benefit $B$ lies within the radius of the` | S |  |  | yes |
| 136 | I589 |  | statement or constant of the design | `A false \ADAPT{} is an \ADAPT{} with $B \le 0$, counted per 540 cells.` | S |  |  | yes |
| 136 | I590 |  | number | `SAR, which stays below 80\% in 10 of 20 splits; in arm B2 inclusion is below` | in 10 of 20 splits; in | in 10 of 20 splits; in | in 10 of 20 splits; in | yes |
| 136 | I590 |  | number | `B2 inclusion is below 80\% in 8 (EATA) and 11 (SAR) splits. The drop in SAR's` | in 8 (EATA) and 11 (SAR) splits | in 8 (EATA) and 11 (SAR) splits | **in 7 (EATA) and 11 (SAR) splits** | yes |
| 136 | I591 |  | number | `that of always adapt in 16 of 20 splits of arm B. At severity 5 mean` | in 16 of 20 splits of arm B | in 16 of 20 splits of arm B | **in 17 of 20 splits of arm B** | yes |
| 136 | I592 |  | number | `of arm B (for SAR it falls in 6 of 20), and mean regret and mean` | falls in 6 of 20) | falls in 6 of 20) | **falls in 5 of 20)** | yes |
| 136 | I593 |  | statement or constant of the design | `Computed with scikit-learn 1.9.0, one role assignment per split and one regressor seed.` | S |  |  | yes |
|  |  |  | statement | `JPEG is JPEG compression; $^{\dagger}$elastic transform, snow and zoom blur.` | S |  |  | no |

### supp/suppR.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 4 | I299 |  | design constant or statement | `The replays and simulations of this section were run on Linux/x86-64 with the pinned library versions (NumPy 2` | S |  |  | no |
| 4 | I300 |  | statement | `With identical inputs, predictions differ slightly between the two platforms, which changes action counts on t` | S |  |  | no |
| 12 | I301 |  | statement or design | `\caption{Interval inclusion (\%) at nominal 90\% when only the listed factor changes. Entries are` | S |  |  | yes |
| 12 | I302 |  | statement or design | `Entries are the mean [minimum, maximum] over ten split assignments; 2,160 CIFAR-10-C cells per` | S |  |  | yes |
| 12 | I303 |  | statement or design | `$^{\dagger}$Configuration of a published study: per-seed/250 trees/random cells is the primary panel, and pool` | S |  |  | yes |
| 12 | I304 |  | inclusion, published split (%) | `gives 60.69, 54.35 and 50.51 for Tent, EATA and SAR, which this replay reproduces` | 60.69, 54.35, 50.51 | 60.69, 54.35, 50.51 | **61.53, 53.84, 48.80** | yes |
| 17 | I305 |  | statement or design | `Holding out complete corruption types accounts for essentially the whole decline. With pipeline, regressor` | S |  |  | yes |
| 17 | I306 |  | mean loss of inclusion (points) | `lowers inclusion by 25.1, 31.8 and 41.2 percentage points on average for Tent, EATA` | 25.1, 31.8, 41.2 | 25.1, 31.8, 41.2 | **25.5, 31.5, 40.9** | yes |
| 17 | I307 |  | largest average effect (points) | `changing the regressor or the pipeline moves inclusion by at most 0.4 points, but` | 0.4 | regressor 0.34, pipeline 0.41* | **regressor 0.34, pipeline 0.65** | yes |
| 17 | I307 |  | largest effect, types held out | `the regressor moves it by up to 2.3 points and the pipeline by up to 4.6` | regressor 2.3 (SAR), pipeline 4.6 (SAR) | regressor 2.4 (SAR), pipeline 4.5 (SAR)* | **regressor 1.4 (SAR), pipeline 3.3 (SAR)** | yes |
| 17 | I308 |  | 12 matched configurations (points) | `the corruption-type effect is between 24.8 and 43.8 points. Holding out semantic groups instead` | 24.8--43.8 | 12 configurations, 24.7--43.7* | **12 configurations, 24.9--43.1** | yes |
| 17 | I309 |  | largest effect of whole groups (points) | `lowers inclusion by at most 1.1 points in any configuration. Single split assignments vary` | 1.1 | 1.1 (range 0.15 to 1.11)* | **1.2 (range 0.04 to 1.22)** | yes |
| 17 | I310 |  | largest regressor or pipeline effect in one split (points) | `points in any configuration. Single split assignments vary more, by up to 8.6 points.` | 8.6 | 8.4* | **10.2** | yes |
| 19 | I311 |  | mean radius, random cells and types | `(Tent 0.0237 and 0.0234; EATA 0.0185 and 0.0182; SAR 0.0136 and 0.0134), because calibration` | Tent 0.0237 and 0.0234; EATA 0.0185 and 0.0182; SAR 0.0136 and 0.0134 | Tent 0.0237 and 0.0234; EATA 0.0185 and 0.0182; SAR 0.0136 and 0.0134 | **Tent 0.0237 and 0.0234; EATA 0.0188 and 0.0185; SAR 0.0137 and 0.0135** | yes |
| 19 | I312 |  | mean absolute error | `rises from 0.0101 to 0.0315, from 0.0081 to 0.0349, and from 0.0061 to 0.0379.` | 0.0101 to 0.0315; 0.0081 to 0.0349; 0.0061 to 0.0379 | 0.0101 to 0.0315; 0.0081 to 0.0349; 0.0061 to 0.0378* | **0.0101 to 0.0316; 0.0082 to 0.0346; 0.0061 to 0.0376** | yes |
| 19 | I313 |  | statement or design | `The radius cannot register an error increase that is absent from its calibration set.` | S |  |  | yes |
| 19 | I314 |  | statement or design | `This is a failure of exchangeability across corruption types, not an effect of model` | S |  |  | yes |
| 19 | I315 |  | Tent inclusion (%) | `held-out configuration, Tent inclusion is 33.1\% on Gaussian noise and 94.2\% on JPEG compression.` | 33.1 and 94.2 | 33.1 and 94.2 | **30.6 and 95.3** | yes |
| 21 | I316 |  | statement or design | `Decision errors changed much less than inclusion, because most missed cells have benefits far` | S |  |  | yes |
| 21 | I317 |  | largest false ADAPT rate, types held out | `$\FAu$ was at most 0.0157, and mean regret was 0.21, 0.15 and 0.16 percentage` | 0.0157 | 0.0157 | **0.0171** | yes |
| 21 | I317 |  | mean regret, types held out (points) | `mean regret was 0.21, 0.15 and 0.16 percentage points against 0.18, 0.15 and 0.16` | 0.21, 0.15, 0.16 | 0.21, 0.15, 0.16 | **0.21, 0.16, 0.16** | yes |
| 21 | I317 |  | mean regret, random cells (points) | `against 0.18, 0.15 and 0.16 under random cells. This is an observation about these` | 0.18, 0.15, 0.16 | 0.18, 0.15, 0.16 | **0.18, 0.16, 0.16** | yes |
| 21 | I318 |  | range over configurations and splits (%) | `observation about these benchmark cells; an interval with 45--70\% inclusion carries no 90\% guarantee.` | 45--70 | 44.3--70.0* | **45.4--69.6** | yes |
| 25 | I319 |  | statement or design | `The median-radius margin row of Tables~\ref{tab:nine-rules} and~\ref{tab:nine-rules-err} does not use $\pm 0.0` | S |  |  | yes |
| 25 | I320 |  | median radius, Tent | `which equals 0.02417 for all six types. The row is thus a smoothed version` | 0.02417 | 0.02417 | **0.02390** | yes |
| 25 | I321 |  | statement or design | `The row is thus a smoothed version of KGA, not an independent threshold. It` | S |  |  | yes |
| 25 | I322 |  | statement or design | `It does not reproduce KGA exactly either. It gives 1,090/328/742 actions against 1,094/334/732, differs` | S |  |  | yes |
| 25 | I323 |  | actions, median-radius margin | `It gives 1,090/328/742 actions against 1,094/334/732, differs from KGA on 44 of the 2,160` | 1,090/328/742 | 1,090/328/742 | **1,096/331/733** | yes |
| 25 | I323 |  | actions, KGA | `actions against 1,094/334/732, differs from KGA on 44 of the 2,160 cells, and makes` | 1,094/334/732 | 1,094/334/732 | **1,094/328/738** | yes |
| 25 | I323 |  | cells that differ | `differs from KGA on 44 of the 2,160 cells, and makes one false \FREEZE{}` | 44 | 44 | **39** | yes |
| 25 | I323, I324 |  | errors, median-radius margin | `makes one false \FREEZE{} ($\FFu = 0.0005$) where KGA makes none. That cell has` | fA 0, fF 1 (FFu 0.0005) | fA 0, fF 1 (FFu 0.0005) | **fA 0, fF 2 (FFu 0.0009)** | no |
| 25 | I325 |  | the false FREEZE cell | `That cell has predicted benefit $-0.0247$, measured benefit $+0.0040$ and KGA radius 0.0267. Regret` | pred -0.0247, B +0.0040, radius 0.0267 | pred -0.0247, B +0.0040, radius 0.0267 | **pred -0.0334, B +0.0005, radius 0.0236; pred -0.0254, B +0.0040, radius 0.0260** | no |
| 25 | I326 |  | regret (points) | `KGA radius 0.0267. Regret is 0.184 against 0.179 percentage points; both round to 0.0018.` | 0.184 / 0.179 | 0.184 / 0.179 | **0.178 / 0.181** | yes |
| 25 | I326 |  | regret (fraction) | `KGA radius 0.0267. Regret is 0.184 against 0.179 percentage points; both round to 0.0018.` | 0.0018 / 0.0018 | 0.0018 / 0.0018 | 0.0018 / 0.0018 | yes |
| 27 | I327 |  | actions, margin 0.02 | `on the same predictions gives 1,116/367/677 actions, no false \ADAPT, one false \FREEZE{} and` | 1,116/367/677 | 1,116/367/677 | **1,119/364/677** | yes |
| 27 | I327 |  | errors, margin 0.02 | `no false \ADAPT, one false \FREEZE{} and regret 0.154 percentage points, slightly lower than` | fA 0, fF 1; KGA fA 0, fF 0 | fA 0, fF 1; KGA fA 0, fF 0 | **fA 1, fF 2; KGA fA 0, fF 1** | no |
| 27 | I327 |  | regret, margin 0.02 (points) | `and regret 0.154 percentage points, slightly lower than KGA. It differs from KGA on` | 0.154 | 0.154 | **0.157** | yes |
| 27 | I328 |  | cells that differ | `It differs from KGA on 55 cells. Table~\ref{tab:add-margin} applies the same margin to the` | 55 | 55 | **65** | yes |
| 31 | I329 |  | statement or design | `\caption{KGA radii and a constant $\pm 0.02$ margin applied to identical benefit predictions. False` | S |  |  | yes |
| 31 | I330 |  | statement or design | `The CIFAR-10-C Tent row uses the published cells; the other rows are replays.}` | S |  |  | yes |
| 36 | I331 |  | statement | `The KGA counts in Table~\ref{tab:add-margin} belong to one assignment of cells to cross-fitting folds.` | S |  |  | yes |
| 36 | I332 |  | number 1 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations on CIFAR-10-C for Tent (none in 71\% of the` | 0 | 0 | 0 | yes |
| 36 | I332 |  | number 2 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations on CIFAR-10-C for Tent (none in 71\% of the` | 3 | 3 | 3 | yes |
| 36 | I332 |  | number 3 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations on CIFAR-10-C for Tent (none in 71\% of the` | 71 | 71 | 71 | yes |
| 36 | I332 |  | number 4 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations on CIFAR-10-C for Tent (none in 71\% of the` | 0 | 0 | 0 | yes |
| 36 | I332 |  | number 5 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations on CIFAR-10-C for Tent (none in 71\% of the` | 1 | 1 | **2** | yes |
| 36 | I332 |  | number 6 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations on CIFAR-10-C for Tent (none in 71\% of the` | 92 | 92 | **66** | yes |
| 36 | I332 |  | number 7 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations on CIFAR-10-C for Tent (none in 71\% of the` | 0 | 0 | 0 | yes |
| 36 | I332 |  | number 8 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations on CIFAR-10-C for Tent (none in 71\% of the` | 1 | 1 | **2** | yes |
| 36 | I332 |  | number 9 of 9 in the sentence | `Over 100 alternative assignments KGA made 0 to 3 false adaptations on CIFAR-10-C for Tent (none in 71\% of the` | 85 | 85 | **88** | yes |
| 38 | I333 |  | statement or design | `First, residual calibration gives no general accuracy advantage over a constant margin. The margin` | S |  |  | yes |
| 38 | I334 |  | panels | `The margin has lower regret on three of the six panels, by a large` | 3 of 6 | 3 of 6 | 3 of 6 | yes |
| 38 | I335 |  | median radius, six panels | `median calibrated radii range from 0.013 to 0.359. On ImageNet-C Tent the $\pm 0.02$` | 0.013--0.359 | 0.014--0.356* | **0.014--0.356** | yes |
| 38 | I336 |  | mean radius, Tent (margin 0.02) | `it was chosen to match the mean interval half-width that KGA had already produced` | (no number) | 0.0234 | **0.0237** | yes |
| 38 | I337 |  | statement or design | `The practical value of calibration is therefore narrower than automatic superiority: it sets the` | S |  |  | yes |
| 132 | I338 |  | statement | `each holding ten dependent cells (five stream seeds and two repeats of one condition)` | S |  |  | yes |
| 141 | I339 |  | pairs below 90% | `Inclusion is below 90\% for 16 of the 18 candidate--type pairs and ranges from` | 16 of 18 | 16 of 18 | 16 of 18 | yes |
| 141 | I339 |  | range (%) | `pairs and ranges from 26.7\% to 96.7\%. The lowest value, SAR on Gaussian noise,` | 26.7 to 96.7 | 26.7 to 96.7 | **20.8 to 95.3** | yes |
| 141 | I340 |  | lowest and highest pair | `The lowest value, SAR on Gaussian noise, is not numerically stable: the same code` | S |  | lowest SAR gaussian_noise; highest Tent jpeg_compression | no |
| 141 | I341 |  | statement or design | `It is far below 90\% in every case. The upper limit of the interval` | S |  |  | yes |
| 141 | I342 |  | pairs with upper limit below 90% | `The upper limit of the interval is below 90\% for 15 pairs. Calibration does` | 15 | 15 | 15 | yes |
| 141 | I343 |  | statement or design | `Calibration does not hold its nominal level on unseen corruption types (Figure~\ref{fig:add-family}).` | S |  |  | yes |
| 150 | I344 |  | missed cells | `Of the 849, 986 and 1,069 missed cells for Tent, EATA and SAR, only` | 849, 986, 1,069 | 849, 986, 1,069 | **831, 997, 1,106** | yes |
| 150 | I344 |  | missed, wrong direction | `only 1, 2 and 2 were wrong-direction commitments; 813, 970 and 1,057 were commitments` | 1, 2, 2 | 1, 2, 2 | **1, 2, 1** | yes |
| 150 | I344 |  | missed, correct direction | `813, 970 and 1,057 were commitments in the correct direction, and the rest were` | 813, 970, 1,057 | 813, 970, 1,057 | **799, 982, 1,095** | yes |
| 150 | I345 |  | median \|B\| of missed cells | `their median $\|B\|$ is 0.25--0.28, about ten to twenty times the radius, so an` | 0.25--0.28 | 0.25--0.28 | **0.26--0.29** | yes |
| 150 | I345 |  | ratio to the median radius | `about ten to twenty times the radius, so an interval can miss the value` | ten to twenty | 11.4--20.7 | **11.8--20.7** | yes |
| 150 | I345 |  | wrong commitments in covered cells | `No wrong-direction commitment occurred in a covered cell. Over all 2,160 cells per candidate,` | [0, 0, 0] | [0, 0, 0] | [0, 0, 0] | yes |
| 150 | I346 |  | false ADAPT rate | `$\FAu$ was 0, 0.0005 and 0.0009. By type, false \ADAPT{} decisions occurred for two` | 0, 0.0005, 0.0009 | 0.0000, 0.0005, 0.0009 | **0.0000, 0.0005, 0.0005** | yes |
| 150 | I347, I348 |  | pairs with false ADAPT (of cells; of ADAPT) | `false \ADAPT{} decisions occurred for two of the 18 candidate--type pairs: 0.28\% of cells` | EATA jpeg_compression: 1/149, 0.28% [0, 0.83], 0.67% [0, 2.4]; SAR pixelate: 2/233, 0.56% [0, 1.39], 0.86% [0, 2.3] | EATA jpeg_compression: 1/149 (u 0.28% [0.00, 0.83], c 0.67% [0.0, 2.4]); SAR pixelate: 2/233 (u 0.56% [0.00, 1.39], c 0.86% [0.0, 2.3]) | **EATA jpeg_compression: 1/152 (u 0.28% [0.00, 0.83], c 0.66% [0.0, 2.3]); SAR pixelate: 1/224 (u 0.28% [0.00, 0.83], c 0.45% [0.0, 1.6])** | yes |
| 150 | I348 |  | pairs without false ADAPT | `and zero for the other 16 pairs. False \FREEZE{} decisions occurred for two further` | 16 | 16 | 16 | yes |
| 150 | I349 |  | pairs with false FREEZE | `False \FREEZE{} decisions occurred for two further pairs, at 0.28\% each (0--0.83\%). For the` | two pairs, 0.28% each [0, 0.83] | Tent gaussian_noise: 1/3 (u 0.28% [0.00, 0.83], c 33.33% [0.0, 100.0]); EATA gaussian_noise: 1/1 (u 0.28% [0.00, 0.83], c 100.00% [100.0, 100.0]) | **Tent gaussian_noise: 1/2 (u 0.28% [0.00, 0.83], c 50.00% [0.0, 100.0]); EATA gaussian_noise: 1/1 (u 0.28% [0.00, 0.83], c 100.00% [100.0, 100.0])** | yes |
| 150 | I350 |  | pairs without an error | `For the 14 pairs without an error the bootstrap interval is degenerate. Taking the` | 14 | 14 | 14 | yes |
| 150 | I351 |  | closed form for 36 groups (%) | `zero affected groups gives a one-sided 95\% upper bound of 8.0\% on the share` | 8.0 | 8.0 | 8.0 | yes |
| 150 | I352 |  | statement or design | `The counts are for one development split; Section~S23.7 gives ranges over 30 splits.` | S |  |  | yes |
| 152 | I353 |  | statement or constant of the design | `They are not protected by the calibration guarantee once coverage fails, and Section~\ref{sec:add-small} shows` | S |  |  | yes |
| 152 | I354 |  | statement or constant of the design | `A held-out type whose benefits were small would not be shielded in this way.` | S |  |  | yes |
| 152 | I355 |  | number | `with severity~1 held out for SAR, 224 of 1,080 decisions were wrong. Section~S23.11 examines a radius` | 224 of 1,080 decisions | 224 of 1,080 decisions | 224 of 1,080 decisions | yes |
| 152 | I356 |  | statement or constant of the design | `Section~S23.11 examines a radius calibrated on corruption types that the fit has not seen.` | S |  |  | yes |
| 156 | I357 |  | statement | `All rules compared here use the same benefit predictions and therefore have the same computational cost; they ` | S |  |  | yes |
| 156 | I358 |  | design constant or statement | `At a lower budget, always-adapt needs no candidate probing and costs about 0.35 times one KGA decision in Tabl` | S |  |  | yes |
| 156 | I359 |  | always-adapt, Tent, pp | `in Table~\ref{tab:add-compute}. Its CIFAR-10-C regret is 0.80, 0.33 and 0.03 percentage points for Tent,` | 0.80 | 0.80 | **0.79** | yes |
| 156 | I359 |  | always-adapt, EATA, pp | `Table~\ref{tab:add-compute}. Its CIFAR-10-C regret is 0.80, 0.33 and 0.03 percentage points for Tent, EATA` | 0.33 | 0.33 | 0.33 | yes |
| 156 | I359 |  | always-adapt, SAR, pp | `CIFAR-10-C regret is 0.80, 0.33 and 0.03 percentage points for Tent, EATA and SAR,` | 0.03 | 0.03 | 0.03 | yes |
| 156 | I359 |  | KGA, Tent, pp | `for Tent, EATA and SAR, against 0.18, 0.16 and 0.17 for KGA, so the` | 0.18 | 0.18 | 0.18 | yes |
| 156 | I359 |  | KGA, EATA, pp | `Tent, EATA and SAR, against 0.18, 0.16 and 0.17 for KGA, so the extra` | 0.16 | 0.16 | **0.17** | yes |
| 156 | I359 |  | KGA, SAR, pp | `and SAR, against 0.18, 0.16 and 0.17 for KGA, so the extra computation lowers` | 0.17 | 0.17 | **0.16** | yes |
| 165 | I360 |  | statement or design | `At equal exposure KGA has no advantage (Table~\ref{tab:add-cost}). On CIFAR-10-C, at least 98.8\% of` | S |  |  | yes |
| 165 | I361 |  | smallest overlap (%) | `at least 98.8\% of KGA's \ADAPT{} cells are among the $k$ highest predictions, and` | 98.8 | 98.80 | **98.43** | yes |
| 165 | I361 |  | largest difference, false ADAPT \| regret (points) | `false-\ADAPT{} counts and regret are almost identical. This is expected: within a fold the` | almost identical | 1 \| 0.002* | **4 \| 0.003** | no |
| 165 | I362 |  | statement or design | `This is expected: within a fold the radius is constant, so KGA thresholds the` | S |  |  | yes |
| 165 | I363 |  | statement or design | `KGA does not improve the ranking of candidate updates. What it supplies is a` | S |  |  | yes |
| 165 | I364 |  | statement or design | `What it supplies is a rule for where to stop.` | S |  |  | yes |
| 167 | I365 |  | panels | `the unrestricted point rule has lower loss on all nine panels, and always-adapt remains` | 9 of 9 | 9 of 9 | 9 of 9 | yes |
| 167 | I365 |  | weight above which KGA is lower than always-adapt, SAR | `until $\lambda$ is about 5. KGA has the lower loss only when a harmful` | about 5 | 5.0* | 4.9 | yes |
| 167 | I366 |  | break-even weight | `above $\lambda^{*} = 5.5$--$11.4$ on CIFAR-10-C, 1.6 and 2.1 on ImageNet-C Tent and SAR,` | 5.5--11.4 | 5.3--11.5* | **5.6--12.4** | yes |
| 167 | I367 |  | break-even range, pooled-seed | `in the pooled-seed study of Table~11 of the main text the CIFAR-10-C range is 2.3--7.5.` | 2.3--7.5 | 2.3--7.5 | **1.5--6.9** | yes |
| 167 | I368 |  | statement or design | `Section~S23.12 gives intervals for the weighted losses. KGA is therefore a reasonable choice when` | S |  |  | yes |
| 167 | I369 |  | statement or design | `KGA is therefore a reasonable choice when harmful updates are several times more costly` | S |  |  | yes |
| 169 | I370 |  | KGA against margin 0.02, random cells | `KGA has higher loss at every $\lambda$ on CIFAR-10-C Tent, lower loss at every` | Tent never lower; EATA always lower; SAR always lower | Tent never lower; EATA always lower; SAR always lower | **Tent 146.9; EATA always lower; SAR always lower** | no |
| 169 | I371 |  | same, types held out | `the corresponding values are 26 for Tent and 2.8 for EATA, and KGA has` | Tent 26; EATA 2.8; SAR always lower | Tent 21.0; EATA 6.9; SAR always lower* | **Tent 56.4; EATA never lower; SAR always lower** | no |
| 240 | I372 |  | correlation | `its correlation with the measured benefit is 0.78--0.79 for all three candidates and varies` | 0.78--0.79 | 0.78--0.79 | 0.78--0.79 | yes |
| 240 | I372 |  | largest spread over seeds | `varies by at most 0.03 across stream seeds. Under the declared budgets, 0.18 to` | 0.03 | 0.023 | **0.022** | yes |
| 240 | I373 |  | declared budgets | `Under the declared budgets, 0.18 to 0.34, the accuracy-scale rule issued 485, 542 and` | 0.18--0.34 | 0.18--0.34 | 0.18--0.34 | yes |
| 240 | I373 |  | ADAPT decisions | `the accuracy-scale rule issued 485, 542 and 475 \ADAPT{} decisions for Tent, EATA and` | 485, 542, 475 | 485, 542, 475 | **483, 539, 475** | yes |
| 240 | I374 |  | cells committed (%) | `It thus committed on 22--25\% of cells, all at severity 5 and all in` | 22--25 | 22--25 | 22--25 | yes |
| 240 | I374 |  | severity of the ADAPT cells | `all at severity 5 and all in the correct direction, and abstained on the` | all severity 5 | {'s1': 0, 's5': 485}; {'s1': 0, 's5': 542}; {'s1': 0, 's5': 475} | **{'s1': 0, 's5': 483}; {'s1': 0, 's5': 539}; {'s1': 0, 's5': 475}** | yes |
| 240 | I375 |  | cells inside the budget (%) | `residual in 96.4\%, 93.1\% and 97.1\% of all cells. On 77, 148 and 34` | 96.4, 93.1, 97.1 | 96.4, 93.1, 97.1 | **96.4, 92.9, 97.1** | yes |
| 240 | I376 |  | committed cells outside the budget | `On 77, 148 and 34 of the committed cells they did not. On 216` | 77, 148, 34 | 77, 148, 34 | **78, 153, 34** | yes |
| 240 | I377 |  | residual in favour of ADAPT | `On 216 of those 259 cells the residual was in the direction that favours` | 216 of 259 | 216 of 259 | **215 of 265** | yes |
| 240 | I378 |  | statement or design | `The absence of wrong decisions is therefore an observation on this grid and not` | S |  |  | yes |
| 242 | I379 |  | statement or design | `The abstentions are costly. The regret of the accuracy-scale rule was 6.11, 5.84 and` | S |  |  | yes |
| 242 | I380 |  | regret of the rule (points) | `The regret of the accuracy-scale rule was 6.11, 5.84 and 7.47 percentage points, against` | 6.11, 5.84, 7.47 | 6.11, 5.84, 7.47 | **6.14, 5.88, 7.47** | yes |
| 242 | I380 |  | KGA regret (points) | `against 0.20, 0.16 and 0.18 for KGA and 0.80, 0.33 and 0.03 for always-adapt.` | 0.20, 0.16, 0.18 | 0.19, 0.16, 0.18* | **0.20, 0.16, 0.19** | yes |
| 242 | I380 |  | always-adapt regret (points) | `for KGA and 0.80, 0.33 and 0.03 for always-adapt. On this grid the rule` | 0.80, 0.33, 0.03 | 0.80, 0.33, 0.03 | **0.79, 0.33, 0.03** | yes |
| 244 | I381 |  | wrong decisions at budget 0 (% of cells) | `13.9--31.7\% of all cells receive a wrong decision. Errors fall as $\beta^{\mathrm{b}}$ grows, while` | 13.9--31.7 | 13.9--31.7 | **14.5--31.7** | yes |
| 244 | I382 |  | EATA at budget 0.10 | `(for EATA at $\beta^{\mathrm{b}} = 0.10$, which covers 68.9\% of cells), so the absence` | wrong 0, covers 68.9 | wrong 0, covers 68.9 | **wrong 0, covers 69.1** | yes |
| 246 | I383 |  | share of cells with opposite actions | `The accuracy-scale rule and KGA never commit in opposite directions under the declared budget.` | never | [0.0, 0.0, 0.0] | [0.0, 0.0, 0.0] | yes |
| 246 | I384 |  | ratio of commitments | `KGA commits on about two and a half to three times as many cells` | 2.5 to 3 | 2.46--2.97* | **2.47--2.94** | yes |
| 246 | I384 |  | KGA wrong decisions | `has far lower regret, with one to three wrong decisions. The KGA rows of` | one to three | [3, 1, 1] | **[6, 3, 0]** | no |
| 246 | I385 |  | Tent false ADAPT here (kga_ht) \| pooled rate there | `there are two false \ADAPT{} decisions here and none there, and for SAR 1,415` | 2 \| 0 | [2, 0, 1] \| 0.0000, 0.0005, 0.0009 | **[4, 2, 0] \| 0.0000, 0.0005, 0.0005** | yes |
| 246 | I385 |  | SAR ADAPT here \| there (pooled: Tent, EATA, SAR) | `for SAR 1,415 \ADAPT{} decisions here and 1,493 there. The accuracy-scale rule allows for` | 1,415 \| 1,493 | 1,412 \| 1,073, 1,217, 1,493* | **1,394 \| 1,070, 1,222, 1,484** | yes |
| 246 | I386 |  | statement or design | `The accuracy-scale rule allows for the whole declared budget and pays for it with` | S |  |  | yes |
| 246 | I387 |  | KGA inclusion, types held out (%) | `relies on exchangeability, and its intervals reached only 47--63\% inclusion on these held-out types.` | 47--63 | 48--63* | **51--65** | yes |

### supp/suppT.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 219 | I594 |  | cost-weighted gate, scaled radius | `a lower weighted loss than the point rule and than KGA with either radius for all three candidates at weights ` | S |  | FALSE: Tent w=5: 0.078 against 0.269/0.221/0.099; Tent w=20: 0.105 against 1.007/0.221/0.102; EATA w=5: 0.062 against 0.113/0.151/0.087; EATA w=20: 0.085 agains | no |
| 219 | I595 |  | cost-weighted gate, weight 5 | `At weight 5 its loss was 0.089, 0.059 and 0.051 points for Tent, EATA and SAR, against 0.287, 0.108 and 0.168` | 0.089, 0.059 and 0.051 | 0.089, 0.059 and 0.051 | **0.078, 0.062 and 0.050** | yes |
| 219 | I595 |  | point rule, weight 5 | `At weight 5 its loss was 0.089, 0.059 and 0.051 points for Tent, EATA and SAR, against 0.287, 0.108 and 0.168` | 0.287, 0.108 and 0.168 | 0.287, 0.108 and 0.168 | **0.269, 0.113 and 0.168** | yes |
| 219 | I596 |  | SAR, weight 5: gate against tuned margin | `It was also below the tuned margin, except for SAR at weight 5 (0.051 against 0.047).` | 0.051 against 0.047 | 0.051 against 0.047 | **0.050 against 0.047** | yes |
| 219 | I596 |  | below the tuned margin in the five other cases, above it for SAR at weight 5 | `It was also below the tuned margin, except for SAR at weight 5 (0.051 against 0.047).` | S |  | true: Tent w=5: 0.078 against 0.229; Tent w=20: 0.105 against 0.237; EATA w=5: 0.062 against 0.067; EATA w=20: 0.085 against 0.086; SAR w=5: 0.050 against 0.047 | yes |
| 219 | I597 |  | gain over KGA scaled, weight 20 | `at weight 20 the gain over KGA with the same radius was only 0.003 to 0.032 points.` | 0.003 to 0.032 | 0.003 to 0.032 | **-0.003 to 0.010** | no |
| 219 | I597, I607 |  | scaled radius: no contrast resolved | `None of these differences excludes zero under both kinds of interval` | S |  | FALSE: 24 contrasts, 1 with both intervals excluding zero, 11 with the bootstrap only; eata w=20 point_rule minus cost_weighted_scaled: both_exclude_zero | no |
| 219 | I598 |  | constant radius against the point rule | `The gate with the constant radius was below the point rule in all six cases` | S |  | true: Tent w=5: 0.118 against 0.269; Tent w=20: 0.214 against 1.007; EATA w=5: 0.077 against 0.113; EATA w=20: 0.156 against 0.416; SAR w=5: 0.081 against 0.168 | yes |
| 219 | I598 |  | constant radius against KGA scaled, weight 20 | `at weight 20 it was above KGA with the scaled radius for all three candidates.` | S |  | true: Tent w=20: 0.214 against 0.102; EATA w=20: 0.156 against 0.095; SAR w=20: 0.126 against 0.093 | yes |
| 223 | I607 |  | either radius: no contrast resolved | `no difference between the gate, with either radius, and the point rule, either KGA gate or the tuned margin ex` | S |  | FALSE: 48 contrasts, 1 with both intervals excluding zero, 13 with the bootstrap only; eata w=20 point_rule minus cost_weighted_scaled: both_exclude_zero | no |

### supp/tab_e1.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 5 | I609 | S34 | Table S34, Tent, Per seed, 250 trees, 0.8: Random cells |  | 90.9 [89.9, 91.5]$^{\dagger}$ | 90.8 [89.8, 91.5]$^{\dagger}$* | **91.0 [90.3, 91.9]$^{\dagger}$** | yes |
| 5 | I609 | S34 | Table S34, Tent, Per seed, 250 trees, 0.8: Semantic groups |  | 89.8 [88.4, 91.2] | 89.9 [88.5, 91.4]* | **89.8 [88.8, 91.0]** | yes |
| 5 | I609 | S34 | Table S34, Tent, Per seed, 250 trees, 0.8: Corruption types |  | 65.9 [63.2, 68.1] | 66.1 [63.1, 68.2]* | **66.1 [64.8, 69.3]** | yes |
| 6 | I609 | S34 | Table S34, Tent, Per seed, 100 trees, 1.0: Random cells |  | 90.8 [90.0, 91.7] | 90.8 [90.0, 91.7] | **90.9 [89.9, 92.0]** | yes |
| 6 | I609 | S34 | Table S34, Tent, Per seed, 100 trees, 1.0: Semantic groups |  | 90.1 [89.3, 90.8] | 90.0 [89.2, 90.8]* | **90.2 [89.4, 90.7]** | yes |
| 6 | I609 | S34 | Table S34, Tent, Per seed, 100 trees, 1.0: Corruption types |  | 65.9 [64.1, 68.8] | 66.0 [64.2, 68.7]* | **65.7 [64.3, 68.7]** | yes |
| 7 | I609 | S34 | Table S34, Tent, Pooled seeds, 250 trees, 0.8: Random cells |  | 90.9 [89.6, 92.5] | 90.9 [89.6, 92.5] | **91.0 [90.2, 92.4]** | yes |
| 7 | I609 | S34 | Table S34, Tent, Pooled seeds, 250 trees, 0.8: Semantic groups |  | 90.4 [88.1, 92.0] | 90.4 [88.1, 92.0] | **90.3 [88.2, 92.5]** | yes |
| 7 | I609 | S34 | Table S34, Tent, Pooled seeds, 250 trees, 0.8: Corruption types |  | 65.8 [60.6, 70.0] | 65.8 [61.3, 70.0]* | **65.4 [62.8, 69.6]** | yes |
| 8 | I609 | S34 | Table S34, Tent, Pooled seeds, 100 trees, 1.0: Random cells |  | 90.7 [89.2, 92.2] | 90.7 [89.2, 92.2] | **90.8 [89.9, 91.9]** | yes |
| 8 | I609 | S34 | Table S34, Tent, Pooled seeds, 100 trees, 1.0: Semantic groups |  | 89.9 [87.1, 92.9] | 89.9 [87.1, 92.9] | **90.0 [88.1, 93.3]** | yes |
| 8 | I609 | S34 | Table S34, Tent, Pooled seeds, 100 trees, 1.0: Corruption types |  | 65.2 [60.7, 70.0]$^{\dagger}$ | 65.0 [60.7, 69.6]$^{\dagger}$* | **64.4 [59.6, 68.1]$^{\dagger}$** | yes |
| 10 | I609 | S34 | Table S34, EATA, Per seed, 250 trees, 0.8: Random cells |  | 90.0 [88.8, 91.5]$^{\dagger}$ | 90.0 [88.6, 91.2]$^{\dagger}$* | **90.2 [89.4, 91.1]$^{\dagger}$** | yes |
| 10 | I609 | S34 | Table S34, EATA, Per seed, 250 trees, 0.8: Semantic groups |  | 89.5 [88.2, 90.4] | 89.4 [88.2, 90.1]* | **89.8 [88.8, 90.4]** | yes |
| 10 | I609 | S34 | Table S34, EATA, Per seed, 250 trees, 0.8: Corruption types |  | 60.0 [58.3, 62.3] | 60.1 [58.2, 62.5]* | **60.3 [58.8, 62.1]** | yes |
| 11 | I609 | S34 | Table S34, EATA, Per seed, 100 trees, 1.0: Random cells |  | 90.0 [88.3, 90.8] | 90.0 [88.3, 90.8] | **90.0 [88.5, 90.5]** | yes |
| 11 | I609 | S34 | Table S34, EATA, Per seed, 100 trees, 1.0: Semantic groups |  | 89.6 [87.9, 90.4] | 89.6 [87.9, 90.4] | 89.6 [87.9, 90.4] | yes |
| 11 | I609 | S34 | Table S34, EATA, Per seed, 100 trees, 1.0: Corruption types |  | 59.2 [57.4, 61.9] | 59.2 [57.5, 62.6]* | **59.8 [58.7, 62.6]** | yes |
| 12 | I609 | S34 | Table S34, EATA, Pooled seeds, 250 trees, 0.8: Random cells |  | 90.7 [89.6, 91.4] | 90.7 [89.7, 91.4]* | **90.6 [89.2, 91.6]** | yes |
| 12 | I609 | S34 | Table S34, EATA, Pooled seeds, 250 trees, 0.8: Semantic groups |  | 89.6 [88.4, 91.5] | 89.6 [88.4, 91.5] | **89.6 [87.8, 91.5]** | yes |
| 12 | I609 | S34 | Table S34, EATA, Pooled seeds, 250 trees, 0.8: Corruption types |  | 58.4 [54.4, 62.3] | 58.4 [54.4, 62.3] | **58.2 [54.6, 61.0]** | yes |
| 13 | I609 | S34 | Table S34, EATA, Pooled seeds, 100 trees, 1.0: Random cells |  | 90.7 [89.6, 91.9] | 90.7 [89.6, 91.9] | **90.6 [89.0, 92.0]** | yes |
| 13 | I609 | S34 | Table S34, EATA, Pooled seeds, 100 trees, 1.0: Semantic groups |  | 89.8 [88.2, 91.7] | 89.8 [88.2, 91.6]* | **89.8 [88.2, 91.0]** | yes |
| 13 | I609 | S34 | Table S34, EATA, Pooled seeds, 100 trees, 1.0: Corruption types |  | 56.7 [52.7, 60.8]$^{\dagger}$ | 56.7 [52.7, 61.2]$^{\dagger}$* | **56.8 [53.8, 60.6]$^{\dagger}$** | yes |
| 15 | I609 | S34 | Table S34, SAR, Per seed, 250 trees, 0.8: Random cells |  | 90.6 [89.5, 91.9]$^{\dagger}$ | 90.5 [89.5, 91.6]$^{\dagger}$* | **90.6 [89.7, 92.1]$^{\dagger}$** | yes |
| 15 | I609 | S34 | Table S34, SAR, Per seed, 250 trees, 0.8: Semantic groups |  | 90.2 [88.8, 91.5] | 90.1 [88.8, 91.4]* | **90.2 [88.9, 91.5]** | yes |
| 15 | I609 | S34 | Table S34, SAR, Per seed, 250 trees, 0.8: Corruption types |  | 46.8 [45.0, 48.7] | 46.8 [44.3, 49.1]* | **47.5 [45.4, 50.6]** | yes |
| 16 | I609 | S34 | Table S34, SAR, Per seed, 100 trees, 1.0: Random cells |  | 90.6 [89.9, 91.5] | 90.6 [89.9, 91.4]* | **90.6 [90.0, 91.5]** | yes |
| 16 | I609 | S34 | Table S34, SAR, Per seed, 100 trees, 1.0: Semantic groups |  | 90.5 [89.5, 91.8] | 90.4 [89.5, 91.9]* | 90.5 [89.5, 91.8] | yes |
| 16 | I609 | S34 | Table S34, SAR, Per seed, 100 trees, 1.0: Corruption types |  | 49.1 [46.9, 51.9] | 49.2 [47.0, 52.1]* | **48.9 [46.1, 50.3]** | yes |
| 17 | I609 | S34 | Table S34, SAR, Pooled seeds, 250 trees, 0.8: Random cells |  | 90.1 [88.7, 92.0] | 90.1 [88.7, 92.0] | **90.1 [89.1, 91.9]** | yes |
| 17 | I609 | S34 | Table S34, SAR, Pooled seeds, 250 trees, 0.8: Semantic groups |  | 89.4 [88.1, 91.3] | 89.4 [88.2, 91.3]* | **89.4 [88.0, 91.2]** | yes |
| 17 | I609 | S34 | Table S34, SAR, Pooled seeds, 250 trees, 0.8: Corruption types |  | 51.4 [46.7, 55.0] | 51.3 [46.7, 54.9]* | **50.8 [46.6, 56.1]** | yes |
| 18 | I609 | S34 | Table S34, SAR, Pooled seeds, 100 trees, 1.0: Random cells |  | 90.1 [89.4, 91.6] | 90.1 [89.4, 91.6] | **90.2 [89.2, 91.9]** | yes |
| 18 | I609 | S34 | Table S34, SAR, Pooled seeds, 100 trees, 1.0: Semantic groups |  | 89.4 [87.9, 90.8] | 89.4 [87.9, 90.8] | **89.4 [88.0, 90.9]** | yes |
| 18 | I609 | S34 | Table S34, SAR, Pooled seeds, 100 trees, 1.0: Corruption types |  | 49.3 [45.9, 51.4]$^{\dagger}$ | 49.3 [46.3, 51.4]$^{\dagger}$* | **50.5 [46.7, 54.0]$^{\dagger}$** | yes |

### supp/tab_e11.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 5 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = declared (0.22--0.34): covered (%) |  | 96.4 | 96.4 | 96.4 | yes |
| 5 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = declared (0.22--0.34): A/F/U |  | 485/0/1675 | 485/0/1675 | **483/0/1677** | yes |
| 5 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = declared (0.22--0.34): false A |  | 0 | 0 | 0 | yes |
| 5 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = declared (0.22--0.34): false F |  | 0 | 0 | 0 | yes |
| 5 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = declared (0.22--0.34): Regret |  | 6.11 | 6.11 | **6.14** | yes |
| 5 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = declared (0.22--0.34): Same action (%) |  | 57.0 | 56.9* | **56.7** | yes |
| 6 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.00: covered (%) |  | 0.2 | 0.2 | 0.2 | yes |
| 6 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.00: A/F/U |  | 1457/81/622 | 1457/81/622 | **1462/87/611** | yes |
| 6 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.00: false A |  | 255 | 255 | **256** | yes |
| 6 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.00: false F |  | 66 | 66 | **68** | yes |
| 6 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.00: Regret |  | 0.43 | 0.43 | **0.41** | yes |
| 6 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.00: Same action (%) |  | 66.2 | 66.3* | **66.5** | yes |
| 7 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.05: covered (%) |  | 52.7 | 52.7 | **52.8** | yes |
| 7 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.05: A/F/U |  | 1119/0/1041 | 1119/0/1041 | **1115/0/1045** | yes |
| 7 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.05: false A |  | 93 | 93 | **90** | yes |
| 7 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.05: false F |  | 0 | 0 | 0 | yes |
| 7 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.05: Regret |  | 0.50 | 0.50 | 0.50 | yes |
| 7 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.05: Same action (%) |  | 71.8 | 71.9* | **72.5** | yes |
| 8 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.10: covered (%) |  | 71.1 | 71.1 | **71.2** | yes |
| 8 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.10: A/F/U |  | 897/0/1263 | 897/0/1263 | **896/0/1264** | yes |
| 8 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.10: false A |  | 6 | 6 | **5** | yes |
| 8 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.10: false F |  | 0 | 0 | 0 | yes |
| 8 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.10: Regret |  | 0.75 | 0.75 | 0.75 | yes |
| 8 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.10: Same action (%) |  | 75.3 | 75.2* | **75.2** | yes |
| 9 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.20: covered (%) |  | 92.7 | 92.7 | **92.6** | yes |
| 9 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.20: A/F/U |  | 710/0/1450 | 710/0/1450 | **709/0/1451** | yes |
| 9 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.20: false A |  | 0 | 0 | 0 | yes |
| 9 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.20: false F |  | 0 | 0 | 0 | yes |
| 9 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.20: Regret |  | 3.21 | 3.21 | **3.23** | yes |
| 9 | I614 | S46 | Table S46, Tent, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.20: Same action (%) |  | 67.5 | 67.3* | **67.2** | yes |
| 10 | I614 | S46 | Table S46, Tent, KGA, held-out type: covered (%) |  | S |  | -- | yes |
| 10 | I614 | S46 | Table S46, Tent, KGA, held-out type: A/F/U |  | 1083/330/747 | 1086/330/744* | **1086/332/742** | yes |
| 10 | I614 | S46 | Table S46, Tent, KGA, held-out type: false A |  | 2 | 2 | **4** | yes |
| 10 | I614 | S46 | Table S46, Tent, KGA, held-out type: false F |  | 1 | 1 | **2** | yes |
| 10 | I614 | S46 | Table S46, Tent, KGA, held-out type: Regret |  | 0.20 | 0.19* | 0.20 | yes |
| 10 | I614 | S46 | Table S46, Tent, KGA, held-out type: Same action (%) |  | S |  | -- | yes |
| 12 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = declared (0.18--0.28): covered (%) |  | 93.1 | 93.1 | **92.9** | yes |
| 12 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = declared (0.18--0.28): A/F/U |  | 542/0/1618 | 542/0/1618 | **539/0/1621** | yes |
| 12 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = declared (0.18--0.28): false A |  | 0 | 0 | 0 | yes |
| 12 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = declared (0.18--0.28): false F |  | 0 | 0 | 0 | yes |
| 12 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = declared (0.18--0.28): Regret |  | 5.84 | 5.84 | **5.88** | yes |
| 12 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = declared (0.18--0.28): Same action (%) |  | 63.4 | 63.4 | 63.4 | yes |
| 13 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.00: covered (%) |  | 0.2 | 0.2 | 0.2 | yes |
| 13 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.00: A/F/U |  | 1431/385/344 | 1431/385/344 | **1427/396/337** | yes |
| 13 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.00: false A |  | 128 | 128 | **133** | yes |
| 13 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.00: false F |  | 172 | 172 | **181** | yes |
| 13 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.00: Regret |  | 0.24 | 0.24 | **0.26** | yes |
| 13 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.00: Same action (%) |  | 68.4 | 68.3* | **67.0** | yes |
| 14 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.05: covered (%) |  | 59.1 | 59.1 | **58.9** | yes |
| 14 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.05: A/F/U |  | 993/0/1167 | 993/0/1167 | **998/0/1162** | yes |
| 14 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.05: false A |  | 7 | 7 | **8** | yes |
| 14 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.05: false F |  | 0 | 0 | 0 | yes |
| 14 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.05: Regret |  | 0.63 | 0.63 | 0.63 | yes |
| 14 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.05: Same action (%) |  | 82.1 | 82.1 | **82.5** | yes |
| 15 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.10: covered (%) |  | 68.9 | 68.9 | **69.1** | yes |
| 15 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.10: A/F/U |  | 877/0/1283 | 877/0/1283 | **876/0/1284** | yes |
| 15 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.10: false A |  | 0 | 0 | 0 | yes |
| 15 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.10: false F |  | 0 | 0 | 0 | yes |
| 15 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.10: Regret |  | 1.20 | 1.20 | **1.21** | yes |
| 15 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.10: Same action (%) |  | 78.9 | 78.9 | **79.0** | yes |
| 16 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.20: covered (%) |  | 90.8 | 90.8 | **90.9** | yes |
| 16 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.20: A/F/U |  | 668/0/1492 | 668/0/1492 | **669/0/1491** | yes |
| 16 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.20: false A |  | 0 | 0 | 0 | yes |
| 16 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.20: false F |  | 0 | 0 | 0 | yes |
| 16 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.20: Regret |  | 4.03 | 4.03 | **4.01** | yes |
| 16 | I614 | S46 | Table S46, EATA, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.20: Same action (%) |  | 69.3 | 69.3 | **69.4** | yes |
| 17 | I614 | S46 | Table S46, EATA, KGA, held-out type: covered (%) |  | S |  | -- | yes |
| 17 | I614 | S46 | Table S46, EATA, KGA, held-out type: A/F/U |  | 1217/115/828 | 1216/116/828* | **1216/114/830** | yes |
| 17 | I614 | S46 | Table S46, EATA, KGA, held-out type: false A |  | 0 | 0 | **2** | yes |
| 17 | I614 | S46 | Table S46, EATA, KGA, held-out type: false F |  | 1 | 1 | 1 | yes |
| 17 | I614 | S46 | Table S46, EATA, KGA, held-out type: Regret |  | 0.16 | 0.16 | 0.16 | yes |
| 17 | I614 | S46 | Table S46, EATA, KGA, held-out type: Same action (%) |  | S |  | -- | yes |
| 19 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = declared (0.22--0.29): covered (%) |  | 97.1 | 97.1 | 97.1 | yes |
| 19 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = declared (0.22--0.29): A/F/U |  | 475/0/1685 | 475/0/1685 | 475/0/1685 | yes |
| 19 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = declared (0.22--0.29): false A |  | 0 | 0 | 0 | yes |
| 19 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = declared (0.22--0.29): false F |  | 0 | 0 | 0 | yes |
| 19 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = declared (0.22--0.29): Regret |  | 7.47 | 7.47 | 7.47 | yes |
| 19 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = declared (0.22--0.29): Same action (%) |  | 56.5 | 56.6* | **57.5** | yes |
| 20 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.00: covered (%) |  | 0.0 | 0.0 | 0.0 | yes |
| 20 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.00: A/F/U |  | 1129/884/147 | 1129/884/147 | 1129/884/147 | yes |
| 20 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.00: false A |  | 0 | 0 | 0 | yes |
| 20 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.00: false F |  | 685 | 685 | 685 | yes |
| 20 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.00: Regret |  | 0.62 | 0.62 | 0.62 | yes |
| 20 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.00: Same action (%) |  | 53.7 | 53.7 | 53.7 | yes |
| 21 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.05: covered (%) |  | 58.6 | 58.6 | 58.6 | yes |
| 21 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.05: A/F/U |  | 873/0/1287 | 873/0/1287 | 873/0/1287 | yes |
| 21 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.05: false A |  | 0 | 0 | 0 | yes |
| 21 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.05: false F |  | 0 | 0 | 0 | yes |
| 21 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.05: Regret |  | 1.50 | 1.50 | 1.50 | yes |
| 21 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.05: Same action (%) |  | 74.9 | 75.0* | **75.9** | yes |
| 22 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.10: covered (%) |  | 66.8 | 66.8 | 66.8 | yes |
| 22 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.10: A/F/U |  | 772/0/1388 | 772/0/1388 | 772/0/1388 | yes |
| 22 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.10: false A |  | 0 | 0 | 0 | yes |
| 22 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.10: false F |  | 0 | 0 | 0 | yes |
| 22 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.10: Regret |  | 2.96 | 2.96 | 2.96 | yes |
| 22 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.10: Same action (%) |  | 70.2 | 70.4* | **71.2** | yes |
| 23 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.20: covered (%) |  | 84.4 | 84.4 | 84.4 | yes |
| 23 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.20: A/F/U |  | 607/0/1553 | 607/0/1553 | **608/0/1552** | yes |
| 23 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.20: false A |  | 0 | 0 | 0 | yes |
| 23 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.20: false F |  | 0 | 0 | 0 | yes |
| 23 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.20: Regret |  | 5.40 | 5.40 | **5.39** | yes |
| 23 | I614 | S46 | Table S46, SAR, Accuracy-scale rule, $\beta^{\mathrm{b}}$ = 0.20: Same action (%) |  | 62.6 | 62.7* | **63.6** | yes |
| 24 | I614 | S46 | Table S46, SAR, KGA, held-out type: covered (%) |  | S |  | -- | yes |
| 24 | I614 | S46 | Table S46, SAR, KGA, held-out type: A/F/U |  | 1415/0/745 | 1412/0/748* | **1394/0/766** | yes |
| 24 | I614 | S46 | Table S46, SAR, KGA, held-out type: false A |  | 1 | 1 | **0** | yes |
| 24 | I614 | S46 | Table S46, SAR, KGA, held-out type: false F |  | 0 | 0 | 0 | yes |
| 24 | I614 | S46 | Table S46, SAR, KGA, held-out type: Regret |  | 0.18 | 0.18 | **0.19** | yes |
| 24 | I614 | S46 | Table S46, SAR, KGA, held-out type: Same action (%) |  | S |  | -- | yes |

### supp/tab_e2.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 7 | I610 | S35 | Table S35, CIFAR-10-C Tent: n |  | 2160 | 2160 | 2160 | yes |
| 7 | I610 | S35 | Table S35, CIFAR-10-C Tent: Median radius |  | 0.024 | 0.024 | 0.024 | yes |
| 7 | I610 | S35 | Table S35, CIFAR-10-C Tent: KGA A/F/U |  | 1094/334/732 | 1094/334/732 | **1094/328/738** | yes |
| 7 | I610 | S35 | Table S35, CIFAR-10-C Tent: KGA false A |  | 0 | 0 | 0 | yes |
| 7 | I610 | S35 | Table S35, CIFAR-10-C Tent: KGA false F |  | 0 | 0 | **1** | yes |
| 7 | I610 | S35 | Table S35, CIFAR-10-C Tent: KGA regret |  | 0.179 | 0.179 | **0.181** | yes |
| 7 | I610 | S35 | Table S35, CIFAR-10-C Tent: margin A/F/U |  | 1116/367/677 | 1116/367/677 | **1119/364/677** | yes |
| 7 | I610 | S35 | Table S35, CIFAR-10-C Tent: margin false A |  | 0 | 0 | **1** | yes |
| 7 | I610 | S35 | Table S35, CIFAR-10-C Tent: margin false F |  | 1 | 1 | **2** | yes |
| 7 | I610 | S35 | Table S35, CIFAR-10-C Tent: margin regret |  | 0.154 | 0.154 | **0.157** | yes |
| 8 | I610 | S35 | Table S35, CIFAR-10-C EATA: n |  | 2160 | 2160 | 2160 | yes |
| 8 | I610 | S35 | Table S35, CIFAR-10-C EATA: Median radius |  | 0.019 | 0.019 | 0.019 | yes |
| 8 | I610 | S35 | Table S35, CIFAR-10-C EATA: KGA A/F/U |  | 1207/119/834 | 1207/118/835* | **1199/107/854** | yes |
| 8 | I610 | S35 | Table S35, CIFAR-10-C EATA: KGA false A |  | 0 | 0 | 0 | yes |
| 8 | I610 | S35 | Table S35, CIFAR-10-C EATA: KGA false F |  | 1 | 1 | 1 | yes |
| 8 | I610 | S35 | Table S35, CIFAR-10-C EATA: KGA regret |  | 0.160 | 0.160 | **0.171** | yes |
| 8 | I610 | S35 | Table S35, CIFAR-10-C EATA: margin A/F/U |  | 1198/106/856 | 1198/106/856 | **1193/104/863** | yes |
| 8 | I610 | S35 | Table S35, CIFAR-10-C EATA: margin false A |  | 0 | 0 | 0 | yes |
| 8 | I610 | S35 | Table S35, CIFAR-10-C EATA: margin false F |  | 1 | 1 | 1 | yes |
| 8 | I610 | S35 | Table S35, CIFAR-10-C EATA: margin regret |  | 0.167 | 0.167 | **0.173** | yes |
| 9 | I610 | S35 | Table S35, CIFAR-10-C SAR: n |  | 2160 | 2160 | 2160 | yes |
| 9 | I610 | S35 | Table S35, CIFAR-10-C SAR: Median radius |  | 0.013 | 0.014* | **0.014** | yes |
| 9 | I610 | S35 | Table S35, CIFAR-10-C SAR: KGA A/F/U |  | 1433/0/727 | 1430/0/730* | **1432/0/728** | yes |
| 9 | I610 | S35 | Table S35, CIFAR-10-C SAR: KGA false A |  | 1 | 1 | 1 | yes |
| 9 | I610 | S35 | Table S35, CIFAR-10-C SAR: KGA false F |  | 0 | 0 | 0 | yes |
| 9 | I610 | S35 | Table S35, CIFAR-10-C SAR: KGA regret |  | 0.165 | 0.166* | **0.164** | yes |
| 9 | I610 | S35 | Table S35, CIFAR-10-C SAR: margin A/F/U |  | 1289/0/871 | 1290/0/870* | **1286/0/874** | yes |
| 9 | I610 | S35 | Table S35, CIFAR-10-C SAR: margin false A |  | 0 | 0 | 0 | yes |
| 9 | I610 | S35 | Table S35, CIFAR-10-C SAR: margin false F |  | 0 | 0 | 0 | yes |
| 9 | I610 | S35 | Table S35, CIFAR-10-C SAR: margin regret |  | 0.275 | 0.274* | **0.277** | yes |
| 10 | I610 | S35 | Table S35, ImageNet-C Tent: n |  | 135 | 135 | 135 | yes |
| 10 | I610 | S35 | Table S35, ImageNet-C Tent: Median radius |  | 0.070 | 0.070 | 0.070 | yes |
| 10 | I610 | S35 | Table S35, ImageNet-C Tent: KGA A/F/U |  | 2/0/133 | 1/0/134* | **1/0/134** | yes |
| 10 | I610 | S35 | Table S35, ImageNet-C Tent: KGA false A |  | 0 | 0 | 0 | yes |
| 10 | I610 | S35 | Table S35, ImageNet-C Tent: KGA false F |  | 0 | 0 | 0 | yes |
| 10 | I610 | S35 | Table S35, ImageNet-C Tent: KGA regret |  | 1.351 | 1.387* | **1.387** | yes |
| 10 | I610 | S35 | Table S35, ImageNet-C Tent: margin A/F/U |  | 34/45/56 | 33/41/61* | **33/41/61** | yes |
| 10 | I610 | S35 | Table S35, ImageNet-C Tent: margin false A |  | 13 | 13 | 13 | yes |
| 10 | I610 | S35 | Table S35, ImageNet-C Tent: margin false F |  | 10 | 7* | **7** | yes |
| 10 | I610 | S35 | Table S35, ImageNet-C Tent: margin regret |  | 1.240 | 1.269* | **1.269** | yes |
| 11 | I610 | S35 | Table S35, ImageNet-C EATA: n |  | 135 | 135 | 135 | yes |
| 11 | I610 | S35 | Table S35, ImageNet-C EATA: Median radius |  | 0.014 | 0.014 | 0.014 | yes |
| 11 | I610 | S35 | Table S35, ImageNet-C EATA: KGA A/F/U |  | 107/1/27 | 107/1/27 | 107/1/27 | yes |
| 11 | I610 | S35 | Table S35, ImageNet-C EATA: KGA false A |  | 0 | 0 | 0 | yes |
| 11 | I610 | S35 | Table S35, ImageNet-C EATA: KGA false F |  | 1 | 1 | 1 | yes |
| 11 | I610 | S35 | Table S35, ImageNet-C EATA: KGA regret |  | 0.313 | 0.313 | 0.313 | yes |
| 11 | I610 | S35 | Table S35, ImageNet-C EATA: margin A/F/U |  | 98/0/37 | 97/0/38* | **97/0/38** | yes |
| 11 | I610 | S35 | Table S35, ImageNet-C EATA: margin false A |  | 0 | 0 | 0 | yes |
| 11 | I610 | S35 | Table S35, ImageNet-C EATA: margin false F |  | 0 | 0 | 0 | yes |
| 11 | I610 | S35 | Table S35, ImageNet-C EATA: margin regret |  | 0.398 | 0.404* | **0.404** | yes |
| 12 | I610 | S35 | Table S35, ImageNet-C SAR: n |  | 135 | 135 | 135 | yes |
| 12 | I610 | S35 | Table S35, ImageNet-C SAR: Median radius |  | 0.359 | 0.356* | **0.356** | yes |
| 12 | I610 | S35 | Table S35, ImageNet-C SAR: KGA A/F/U |  | 8/2/125 | 8/2/125 | 8/2/125 | yes |
| 12 | I610 | S35 | Table S35, ImageNet-C SAR: KGA false A |  | 2 | 2 | 2 | yes |
| 12 | I610 | S35 | Table S35, ImageNet-C SAR: KGA false F |  | 0 | 0 | 0 | yes |
| 12 | I610 | S35 | Table S35, ImageNet-C SAR: KGA regret |  | 3.482 | 3.482 | 3.482 | yes |
| 12 | I610 | S35 | Table S35, ImageNet-C SAR: margin A/F/U |  | 80/28/27 | 80/26/29* | **80/26/29** | yes |
| 12 | I610 | S35 | Table S35, ImageNet-C SAR: margin false A |  | 3 | 3 | 3 | yes |
| 12 | I610 | S35 | Table S35, ImageNet-C SAR: margin false F |  | 15 | 13* | **13** | yes |
| 12 | I610 | S35 | Table S35, ImageNet-C SAR: margin regret |  | 1.083 | 1.083 | 1.083 | yes |

### supp/tab_e8.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 5 | I611 | S41 | Table S41, Tent, contrast: Inclusion [95% interval] |  | 49.2 [33.3, 65.0] | 49.2 [33.3, 65.0] | **48.3 [32.8, 63.6]** | yes |
| 5 | I611 | S41 | Table S41, Tent, contrast: MAE |  | 0.0716 | 0.0716 | **0.0717** | yes |
| 5 | I611 | S41 | Table S41, Tent, contrast: Mean radius |  | 0.0200 | 0.0200 | **0.0190** | yes |
| 5 | I611 | S41 | Table S41, Tent, contrast: A/F |  | 180/76 | 180/76 | 180/76 | yes |
| 5 | I611 | S41 | Table S41, Tent, contrast: false A |  | 0 | 0 | 0 | yes |
| 5 | I611 | S41 | Table S41, Tent, contrast: false F |  | 0 | 0 | 0 | yes |
| 6 | I611 | S41 | Table S41, Tent, defocus blur: Inclusion [95% interval] |  | 49.7 [33.3, 65.8] | 49.7 [33.3, 65.8] | **49.7 [33.3, 66.1]** | yes |
| 6 | I611 | S41 | Table S41, Tent, defocus blur: MAE |  | 0.0499 | 0.0499 | 0.0499 | yes |
| 6 | I611 | S41 | Table S41, Tent, defocus blur: Mean radius |  | 0.0247 | 0.0247 | **0.0258** | yes |
| 6 | I611 | S41 | Table S41, Tent, defocus blur: A/F |  | 180/69 | 180/69 | **180/71** | yes |
| 6 | I611 | S41 | Table S41, Tent, defocus blur: false A |  | 0 | 0 | 0 | yes |
| 6 | I611 | S41 | Table S41, Tent, defocus blur: false F |  | 0 | 0 | 0 | yes |
| 7 | I611 | S41 | Table S41, Tent, fog: Inclusion [95% interval] |  | 77.5 [69.4, 85.6] | 77.5 [69.4, 85.6] | **84.4 [76.9, 91.4]** | yes |
| 7 | I611 | S41 | Table S41, Tent, fog: MAE |  | 0.0150 | 0.0150 | **0.0119** | yes |
| 7 | I611 | S41 | Table S41, Tent, fog: Mean radius |  | 0.0207 | 0.0207 | **0.0216** | yes |
| 7 | I611 | S41 | Table S41, Tent, fog: A/F |  | 180/76 | 180/76 | **180/77** | yes |
| 7 | I611 | S41 | Table S41, Tent, fog: false A |  | 0 | 0 | 0 | yes |
| 7 | I611 | S41 | Table S41, Tent, fog: false F |  | 0 | 0 | 0 | yes |
| 8 | I611 | S41 | Table S41, Tent, gaussian noise: Inclusion [95% interval] |  | 33.1 [21.9, 44.2] | 33.1 [21.9, 44.2] | **30.6 [19.2, 42.5]** | yes |
| 8 | I611 | S41 | Table S41, Tent, gaussian noise: MAE |  | 0.0379 | 0.0379 | **0.0434** | yes |
| 8 | I611 | S41 | Table S41, Tent, gaussian noise: Mean radius |  | 0.0247 | 0.0247 | **0.0243** | yes |
| 8 | I611 | S41 | Table S41, Tent, gaussian noise: A/F |  | 271/3 | 271/3 | **271/2** | yes |
| 8 | I611 | S41 | Table S41, Tent, gaussian noise: false A |  | 0 | 0 | 0 | yes |
| 8 | I611 | S41 | Table S41, Tent, gaussian noise: false F |  | 1 | 1 | 1 | yes |
| 9 | I611 | S41 | Table S41, Tent, jpeg compression: Inclusion [95% interval] |  | 94.2 [89.7, 97.8] | 94.2 [89.7, 97.8] | **95.3 [91.7, 98.3]** | yes |
| 9 | I611 | S41 | Table S41, Tent, jpeg compression: MAE |  | 0.0090 | 0.0090 | **0.0091** | yes |
| 9 | I611 | S41 | Table S41, Tent, jpeg compression: Mean radius |  | 0.0251 | 0.0251 | **0.0254** | yes |
| 9 | I611 | S41 | Table S41, Tent, jpeg compression: A/F |  | 82/46 | 82/46 | **79/48** | yes |
| 9 | I611 | S41 | Table S41, Tent, jpeg compression: false A |  | 0 | 0 | 0 | yes |
| 9 | I611 | S41 | Table S41, Tent, jpeg compression: false F |  | 0 | 0 | 0 | yes |
| 10 | I611 | S41 | Table S41, Tent, pixelate: Inclusion [95% interval] |  | 60.6 [45.8, 75.0] | 60.6 [45.8, 75.0] | **60.8 [46.1, 75.3]** | yes |
| 10 | I611 | S41 | Table S41, Tent, pixelate: MAE |  | 0.0221 | 0.0221 | **0.0218** | yes |
| 10 | I611 | S41 | Table S41, Tent, pixelate: Mean radius |  | 0.0215 | 0.0215 | **0.0214** | yes |
| 10 | I611 | S41 | Table S41, Tent, pixelate: A/F |  | 180/65 | 180/65 | **180/66** | yes |
| 10 | I611 | S41 | Table S41, Tent, pixelate: false A |  | 0 | 0 | 0 | yes |
| 10 | I611 | S41 | Table S41, Tent, pixelate: false F |  | 0 | 0 | 0 | yes |
| 12 | I611 | S41 | Table S41, EATA, contrast: Inclusion [95% interval] |  | 48.3 [33.0, 63.9] | 48.3 [33.0, 63.9] | **49.2 [33.1, 65.0]** | yes |
| 12 | I611 | S41 | Table S41, EATA, contrast: MAE |  | 0.0777 | 0.0777 | **0.0775** | yes |
| 12 | I611 | S41 | Table S41, EATA, contrast: Mean radius |  | 0.0161 | 0.0161 | **0.0160** | yes |
| 12 | I611 | S41 | Table S41, EATA, contrast: A/F |  | 180/30 | 180/30 | **180/28** | yes |
| 12 | I611 | S41 | Table S41, EATA, contrast: false A |  | 0 | 0 | 0 | yes |
| 12 | I611 | S41 | Table S41, EATA, contrast: false F |  | 0 | 0 | 0 | yes |
| 13 | I611 | S41 | Table S41, EATA, defocus blur: Inclusion [95% interval] |  | 49.2 [32.5, 65.0] | 49.2 [32.5, 65.0] | **49.2 [32.8, 65.3]** | yes |
| 13 | I611 | S41 | Table S41, EATA, defocus blur: MAE |  | 0.0535 | 0.0535 | **0.0510** | yes |
| 13 | I611 | S41 | Table S41, EATA, defocus blur: Mean radius |  | 0.0174 | 0.0174 | **0.0183** | yes |
| 13 | I611 | S41 | Table S41, EATA, defocus blur: A/F |  | 180/21 | 180/21 | **180/16** | yes |
| 13 | I611 | S41 | Table S41, EATA, defocus blur: false A |  | 0 | 0 | 0 | yes |
| 13 | I611 | S41 | Table S41, EATA, defocus blur: false F |  | 0 | 0 | 0 | yes |
| 14 | I611 | S41 | Table S41, EATA, fog: Inclusion [95% interval] |  | 48.6 [33.0, 65.0] | 48.6 [33.0, 65.0] | **50.3 [35.6, 65.8]** | yes |
| 14 | I611 | S41 | Table S41, EATA, fog: MAE |  | 0.0347 | 0.0348* | **0.0301** | yes |
| 14 | I611 | S41 | Table S41, EATA, fog: Mean radius |  | 0.0169 | 0.0169 | **0.0179** | yes |
| 14 | I611 | S41 | Table S41, EATA, fog: A/F |  | 180/29 | 180/29 | **180/24** | yes |
| 14 | I611 | S41 | Table S41, EATA, fog: false A |  | 0 | 0 | 0 | yes |
| 14 | I611 | S41 | Table S41, EATA, fog: false F |  | 0 | 0 | 0 | yes |
| 15 | I611 | S41 | Table S41, EATA, gaussian noise: Inclusion [95% interval] |  | 28.1 [18.6, 37.8] | 28.1 [18.6, 37.8] | **21.9 [12.5, 31.9]** | yes |
| 15 | I611 | S41 | Table S41, EATA, gaussian noise: MAE |  | 0.0347 | 0.0347 | **0.0446** | yes |
| 15 | I611 | S41 | Table S41, EATA, gaussian noise: Mean radius |  | 0.0175 | 0.0175 | **0.0181** | yes |
| 15 | I611 | S41 | Table S41, EATA, gaussian noise: A/F |  | 348/1 | 348/1 | **350/1** | yes |
| 15 | I611 | S41 | Table S41, EATA, gaussian noise: false A |  | 0 | 0 | 0 | yes |
| 15 | I611 | S41 | Table S41, EATA, gaussian noise: false F |  | 1 | 1 | 1 | yes |
| 16 | I611 | S41 | Table S41, EATA, jpeg compression: Inclusion [95% interval] |  | 96.7 [93.6, 98.6] | 96.7 [93.6, 98.6] | **93.6 [88.6, 97.2]** | yes |
| 16 | I611 | S41 | Table S41, EATA, jpeg compression: MAE |  | 0.0076 | 0.0076 | **0.0083** | yes |
| 16 | I611 | S41 | Table S41, EATA, jpeg compression: Mean radius |  | 0.0201 | 0.0201 | **0.0200** | yes |
| 16 | I611 | S41 | Table S41, EATA, jpeg compression: A/F |  | 149/5 | 149/5 | **152/4** | yes |
| 16 | I611 | S41 | Table S41, EATA, jpeg compression: false A |  | 1 | 1 | 1 | yes |
| 16 | I611 | S41 | Table S41, EATA, jpeg compression: false F |  | 0 | 0 | 0 | yes |
| 17 | I611 | S41 | Table S41, EATA, pixelate: Inclusion [95% interval] |  | 55.3 [39.7, 70.6] | 55.3 [39.7, 70.6] | **58.9 [44.7, 73.6]** | yes |
| 17 | I611 | S41 | Table S41, EATA, pixelate: MAE |  | 0.0185 | 0.0185 | **0.0176** | yes |
| 17 | I611 | S41 | Table S41, EATA, pixelate: Mean radius |  | 0.0173 | 0.0173 | **0.0177** | yes |
| 17 | I611 | S41 | Table S41, EATA, pixelate: A/F |  | 180/15 | 180/15 | **180/17** | yes |
| 17 | I611 | S41 | Table S41, EATA, pixelate: false A |  | 0 | 0 | 0 | yes |
| 17 | I611 | S41 | Table S41, EATA, pixelate: false F |  | 0 | 0 | 0 | yes |
| 19 | I611 | S41 | Table S41, SAR, contrast: Inclusion [95% interval] |  | 48.6 [32.8, 64.4] | 48.6 [32.8, 64.4] | 48.6 [32.8, 64.4] | yes |
| 19 | I611 | S41 | Table S41, SAR, contrast: MAE |  | 0.0856 | 0.0856 | **0.0852** | yes |
| 19 | I611 | S41 | Table S41, SAR, contrast: Mean radius |  | 0.0119 | 0.0119 | 0.0119 | yes |
| 19 | I611 | S41 | Table S41, SAR, contrast: A/F |  | 180/0 | 180/0 | 180/0 | yes |
| 19 | I611 | S41 | Table S41, SAR, contrast: false A |  | 0 | 0 | 0 | yes |
| 19 | I611 | S41 | Table S41, SAR, contrast: false F |  | 0 | 0 | 0 | yes |
| 20 | I611 | S41 | Table S41, SAR, defocus blur: Inclusion [95% interval] |  | 50.0 [33.3, 66.7] | 50.0 [33.3, 66.7] | 50.0 [33.3, 66.7] | yes |
| 20 | I611 | S41 | Table S41, SAR, defocus blur: MAE |  | 0.0515 | 0.0515 | **0.0512** | yes |
| 20 | I611 | S41 | Table S41, SAR, defocus blur: Mean radius |  | 0.0140 | 0.0140 | **0.0143** | yes |
| 20 | I611 | S41 | Table S41, SAR, defocus blur: A/F |  | 180/0 | 180/0 | 180/0 | yes |
| 20 | I611 | S41 | Table S41, SAR, defocus blur: false A |  | 0 | 0 | 0 | yes |
| 20 | I611 | S41 | Table S41, SAR, defocus blur: false F |  | 0 | 0 | 0 | yes |
| 21 | I611 | S41 | Table S41, SAR, fog: Inclusion [95% interval] |  | 49.2 [33.3, 65.6] | 49.2 [33.3, 65.6] | 49.2 [33.3, 65.6] | yes |
| 21 | I611 | S41 | Table S41, SAR, fog: MAE |  | 0.0458 | 0.0457* | **0.0463** | yes |
| 21 | I611 | S41 | Table S41, SAR, fog: Mean radius |  | 0.0122 | 0.0122 | **0.0123** | yes |
| 21 | I611 | S41 | Table S41, SAR, fog: A/F |  | 180/0 | 180/0 | 180/0 | yes |
| 21 | I611 | S41 | Table S41, SAR, fog: false A |  | 0 | 0 | 0 | yes |
| 21 | I611 | S41 | Table S41, SAR, fog: false F |  | 0 | 0 | 0 | yes |
| 22 | I611 | S41 | Table S41, SAR, gaussian noise: Inclusion [95% interval] |  | 26.7 [21.9, 31.7] | 26.7 [21.9, 31.7] | **20.8 [15.6, 26.4]** | yes |
| 22 | I611 | S41 | Table S41, SAR, gaussian noise: MAE |  | 0.0176 | 0.0176 | **0.0211** | yes |
| 22 | I611 | S41 | Table S41, SAR, gaussian noise: Mean radius |  | 0.0117 | 0.0117 | **0.0118** | yes |
| 22 | I611 | S41 | Table S41, SAR, gaussian noise: A/F |  | 360/0 | 360/0 | 360/0 | yes |
| 22 | I611 | S41 | Table S41, SAR, gaussian noise: false A |  | 0 | 0 | 0 | yes |
| 22 | I611 | S41 | Table S41, SAR, gaussian noise: false F |  | 0 | 0 | 0 | yes |
| 23 | I611 | S41 | Table S41, SAR, jpeg compression: Inclusion [95% interval] |  | 44.7 [30.0, 58.9] | 44.7 [30.0, 58.9] | **41.4 [27.8, 54.7]** | yes |
| 23 | I611 | S41 | Table S41, SAR, jpeg compression: MAE |  | 0.0250 | 0.0250 | **0.0212** | yes |
| 23 | I611 | S41 | Table S41, SAR, jpeg compression: Mean radius |  | 0.0126 | 0.0126 | **0.0128** | yes |
| 23 | I611 | S41 | Table S41, SAR, jpeg compression: A/F |  | 360/0 | 360/0 | 360/0 | yes |
| 23 | I611 | S41 | Table S41, SAR, jpeg compression: false A |  | 0 | 0 | 0 | yes |
| 23 | I611 | S41 | Table S41, SAR, jpeg compression: false F |  | 0 | 0 | 0 | yes |
| 24 | I611 | S41 | Table S41, SAR, pixelate: Inclusion [95% interval] |  | 83.9 [77.5, 90.0] | 83.9 [77.5, 90.0] | **82.8 [76.1, 89.2]** | yes |
| 24 | I611 | S41 | Table S41, SAR, pixelate: MAE |  | 0.0071 | 0.0071 | **0.0072** | yes |
| 24 | I611 | S41 | Table S41, SAR, pixelate: Mean radius |  | 0.0124 | 0.0124 | **0.0123** | yes |
| 24 | I611 | S41 | Table S41, SAR, pixelate: A/F |  | 233/0 | 233/0 | **224/0** | yes |
| 24 | I611 | S41 | Table S41, SAR, pixelate: false A |  | 2 | 2 | **1** | yes |
| 24 | I611 | S41 | Table S41, SAR, pixelate: false F |  | 0 | 0 | 0 | yes |

### supp/tab_e9.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 7 | I613 | S42 | Table S42, CIFAR-10-C Tent: k |  | 1094 | 1094 | 1094 | yes |
| 7 | I613 | S42 | Table S42, CIFAR-10-C Tent: KGA false A |  | 0 | 0 | 0 | yes |
| 7 | I613 | S42 | Table S42, CIFAR-10-C Tent: Top-k false A |  | 0 | 0 | 0 | yes |
| 7 | I613 | S42 | Table S42, CIFAR-10-C Tent: KGA regret |  | 0.18 | 0.18 | 0.18 | yes |
| 7 | I613 | S42 | Table S42, CIFAR-10-C Tent: Top-k regret |  | 0.18 | 0.18 | 0.18 | yes |
| 7 | I613 | S42 | Table S42, CIFAR-10-C Tent: point A |  | 1470 | 1471* | **1467** | yes |
| 7 | I613 | S42 | Table S42, CIFAR-10-C Tent: point false A |  | 89 | 88* | **90** | yes |
| 7 | I613 | S42 | Table S42, CIFAR-10-C Tent: point loss 1 |  | 0.04 | 0.04 | 0.04 | yes |
| 7 | I613 | S42 | Table S42, CIFAR-10-C Tent: point loss 5 |  | 0.13 | 0.13 | 0.13 | yes |
| 7 | I613 | S42 | Table S42, CIFAR-10-C Tent: point loss 20 |  | 0.47 | 0.46* | **0.49** | yes |
| 7 | I613 | S42 | Table S42, CIFAR-10-C Tent: KGA loss 5 |  | 0.18 | 0.18 | 0.18 | yes |
| 7 | I613 | S42 | Table S42, CIFAR-10-C Tent: KGA loss 20 |  | 0.18 | 0.18 | 0.18 | yes |
| 7 | I613 | S42 | Table S42, CIFAR-10-C Tent: break-even weight |  | 7.3 | 7.4* | **7.0** | yes |
| 8 | I613 | S42 | Table S42, CIFAR-10-C EATA: k |  | 1207 | 1207 | **1199** | yes |
| 8 | I613 | S42 | Table S42, CIFAR-10-C EATA: KGA false A |  | 0 | 0 | 0 | yes |
| 8 | I613 | S42 | Table S42, CIFAR-10-C EATA: Top-k false A |  | 0 | 0 | 0 | yes |
| 8 | I613 | S42 | Table S42, CIFAR-10-C EATA: KGA regret |  | 0.16 | 0.16 | **0.17** | yes |
| 8 | I613 | S42 | Table S42, CIFAR-10-C EATA: Top-k regret |  | 0.16 | 0.16 | **0.17** | yes |
| 8 | I613 | S42 | Table S42, CIFAR-10-C EATA: point A |  | 1590 | 1590 | **1584** | yes |
| 8 | I613 | S42 | Table S42, CIFAR-10-C EATA: point false A |  | 70 | 70 | **67** | yes |
| 8 | I613 | S42 | Table S42, CIFAR-10-C EATA: point loss 1 |  | 0.03 | 0.03 | 0.03 | yes |
| 8 | I613 | S42 | Table S42, CIFAR-10-C EATA: point loss 5 |  | 0.08 | 0.08 | 0.08 | yes |
| 8 | I613 | S42 | Table S42, CIFAR-10-C EATA: point loss 20 |  | 0.27 | 0.27 | 0.27 | yes |
| 8 | I613 | S42 | Table S42, CIFAR-10-C EATA: KGA loss 5 |  | 0.16 | 0.16 | **0.17** | yes |
| 8 | I613 | S42 | Table S42, CIFAR-10-C EATA: KGA loss 20 |  | 0.16 | 0.16 | **0.17** | yes |
| 8 | I613 | S42 | Table S42, CIFAR-10-C EATA: break-even weight |  | 11.4 | 11.4 | **12.4** | yes |
| 9 | I613 | S42 | Table S42, CIFAR-10-C SAR: k |  | 1433 | 1430* | **1432** | yes |
| 9 | I613 | S42 | Table S42, CIFAR-10-C SAR: KGA false A |  | 1 | 1 | 1 | yes |
| 9 | I613 | S42 | Table S42, CIFAR-10-C SAR: Top-k false A |  | 0 | 0 | 0 | yes |
| 9 | I613 | S42 | Table S42, CIFAR-10-C SAR: KGA regret |  | 0.17 | 0.17 | **0.16** | yes |
| 9 | I613 | S42 | Table S42, CIFAR-10-C SAR: Top-k regret |  | 0.16 | 0.16 | 0.16 | yes |
| 9 | I613 | S42 | Table S42, CIFAR-10-C SAR: point A |  | 2008 | 2010* | **2001** | yes |
| 9 | I613 | S42 | Table S42, CIFAR-10-C SAR: point false A |  | 142 | 142 | **137** | yes |
| 9 | I613 | S42 | Table S42, CIFAR-10-C SAR: point loss 1 |  | 0.03 | 0.03 | 0.03 | yes |
| 9 | I613 | S42 | Table S42, CIFAR-10-C SAR: point loss 5 |  | 0.11 | 0.11 | 0.11 | yes |
| 9 | I613 | S42 | Table S42, CIFAR-10-C SAR: point loss 20 |  | 0.42 | 0.42 | **0.41** | yes |
| 9 | I613 | S42 | Table S42, CIFAR-10-C SAR: KGA loss 5 |  | 0.17 | 0.17 | **0.16** | yes |
| 9 | I613 | S42 | Table S42, CIFAR-10-C SAR: KGA loss 20 |  | 0.17 | 0.17 | **0.16** | yes |
| 9 | I613 | S42 | Table S42, CIFAR-10-C SAR: break-even weight |  | 7.7 | 7.7 | 7.7 | yes |
| 11 | I613 | S42 | Table S42, CIFAR-10-C Tent, held-out type: k |  | 1083 | 1086* | **1086** | yes |
| 11 | I613 | S42 | Table S42, CIFAR-10-C Tent, held-out type: KGA false A |  | 2 | 2 | **4** | yes |
| 11 | I613 | S42 | Table S42, CIFAR-10-C Tent, held-out type: Top-k false A |  | 1 | 1 | **0** | yes |
| 11 | I613 | S42 | Table S42, CIFAR-10-C Tent, held-out type: KGA regret |  | 0.20 | 0.19* | 0.20 | yes |
| 11 | I613 | S42 | Table S42, CIFAR-10-C Tent, held-out type: Top-k regret |  | 0.20 | 0.20 | 0.20 | yes |
| 11 | I613 | S42 | Table S42, CIFAR-10-C Tent, held-out type: point A |  | 1479 | 1479 | **1470** | yes |
| 11 | I613 | S42 | Table S42, CIFAR-10-C Tent, held-out type: point false A |  | 100 | 100 | **98** | yes |
| 11 | I613 | S42 | Table S42, CIFAR-10-C Tent, held-out type: point loss 1 |  | 0.05 | 0.05 | 0.05 | yes |
| 11 | I613 | S42 | Table S42, CIFAR-10-C Tent, held-out type: point loss 5 |  | 0.18 | 0.18 | 0.18 | yes |
| 11 | I613 | S42 | Table S42, CIFAR-10-C Tent, held-out type: point loss 20 |  | 0.69 | 0.69 | **0.67** | yes |
| 11 | I613 | S42 | Table S42, CIFAR-10-C Tent, held-out type: KGA loss 5 |  | 0.20 | 0.20 | 0.20 | yes |
| 11 | I613 | S42 | Table S42, CIFAR-10-C Tent, held-out type: KGA loss 20 |  | 0.21 | 0.20* | 0.21 | yes |
| 11 | I613 | S42 | Table S42, CIFAR-10-C Tent, held-out type: break-even weight |  | 5.5 | 5.3* | **5.6** | yes |
| 12 | I613 | S42 | Table S42, CIFAR-10-C EATA, held-out type: k |  | 1217 | 1216* | **1216** | yes |
| 12 | I613 | S42 | Table S42, CIFAR-10-C EATA, held-out type: KGA false A |  | 0 | 0 | **2** | yes |
| 12 | I613 | S42 | Table S42, CIFAR-10-C EATA, held-out type: Top-k false A |  | 1 | 1 | **0** | yes |
| 12 | I613 | S42 | Table S42, CIFAR-10-C EATA, held-out type: KGA regret |  | 0.16 | 0.16 | 0.16 | yes |
| 12 | I613 | S42 | Table S42, CIFAR-10-C EATA, held-out type: Top-k regret |  | 0.16 | 0.16 | 0.16 | yes |
| 12 | I613 | S42 | Table S42, CIFAR-10-C EATA, held-out type: point A |  | 1595 | 1594* | **1594** | yes |
| 12 | I613 | S42 | Table S42, CIFAR-10-C EATA, held-out type: point false A |  | 72 | 71* | **71** | yes |
| 12 | I613 | S42 | Table S42, CIFAR-10-C EATA, held-out type: point loss 1 |  | 0.03 | 0.03 | 0.03 | yes |
| 12 | I613 | S42 | Table S42, CIFAR-10-C EATA, held-out type: point loss 5 |  | 0.08 | 0.08 | 0.08 | yes |
| 12 | I613 | S42 | Table S42, CIFAR-10-C EATA, held-out type: point loss 20 |  | 0.27 | 0.27 | **0.29** | yes |
| 12 | I613 | S42 | Table S42, CIFAR-10-C EATA, held-out type: KGA loss 5 |  | 0.16 | 0.16 | **0.17** | yes |
| 12 | I613 | S42 | Table S42, CIFAR-10-C EATA, held-out type: KGA loss 20 |  | 0.16 | 0.16 | **0.19** | yes |
| 12 | I613 | S42 | Table S42, CIFAR-10-C EATA, held-out type: break-even weight |  | 11.4 | 11.5* | **12.3** | yes |
| 13 | I613 | S42 | Table S42, CIFAR-10-C SAR, held-out type: k |  | 1415 | 1412* | **1394** | yes |
| 13 | I613 | S42 | Table S42, CIFAR-10-C SAR, held-out type: KGA false A |  | 1 | 1 | **0** | yes |
| 13 | I613 | S42 | Table S42, CIFAR-10-C SAR, held-out type: Top-k false A |  | 0 | 0 | 0 | yes |
| 13 | I613 | S42 | Table S42, CIFAR-10-C SAR, held-out type: KGA regret |  | 0.18 | 0.18 | **0.19** | yes |
| 13 | I613 | S42 | Table S42, CIFAR-10-C SAR, held-out type: Top-k regret |  | 0.18 | 0.18 | **0.19** | yes |
| 13 | I613 | S42 | Table S42, CIFAR-10-C SAR, held-out type: point A |  | 1979 | 1984* | **1976** | yes |
| 13 | I613 | S42 | Table S42, CIFAR-10-C SAR, held-out type: point false A |  | 130 | 133* | **124** | yes |
| 13 | I613 | S42 | Table S42, CIFAR-10-C SAR, held-out type: point loss 1 |  | 0.03 | 0.03 | 0.03 | yes |
| 13 | I613 | S42 | Table S42, CIFAR-10-C SAR, held-out type: point loss 5 |  | 0.11 | 0.10* | **0.10** | yes |
| 13 | I613 | S42 | Table S42, CIFAR-10-C SAR, held-out type: point loss 20 |  | 0.38 | 0.38 | **0.36** | yes |
| 13 | I613 | S42 | Table S42, CIFAR-10-C SAR, held-out type: KGA loss 5 |  | 0.18 | 0.18 | **0.19** | yes |
| 13 | I613 | S42 | Table S42, CIFAR-10-C SAR, held-out type: KGA loss 20 |  | 0.18 | 0.18 | **0.19** | yes |
| 13 | I613 | S42 | Table S42, CIFAR-10-C SAR, held-out type: break-even weight |  | 9.2 | 9.3* | **10.3** | yes |
| 15 | I613 | S42 | Table S42, ImageNet-C Tent: k |  | 2 | 1* | **1** | yes |
| 15 | I613 | S42 | Table S42, ImageNet-C Tent: KGA false A |  | 0 | 0 | 0 | yes |
| 15 | I613 | S42 | Table S42, ImageNet-C Tent: Top-k false A |  | 1 | 0* | **0** | yes |
| 15 | I613 | S42 | Table S42, ImageNet-C Tent: KGA regret |  | 1.35 | 1.39* | **1.39** | yes |
| 15 | I613 | S42 | Table S42, ImageNet-C Tent: Top-k regret |  | 1.44 | 1.39* | **1.39** | yes |
| 15 | I613 | S42 | Table S42, ImageNet-C Tent: point A |  | 57 | 57 | 57 | yes |
| 15 | I613 | S42 | Table S42, ImageNet-C Tent: point false A |  | 22 | 22 | 22 | yes |
| 15 | I613 | S42 | Table S42, ImageNet-C Tent: point loss 1 |  | 1.07 | 1.07 | 1.07 | yes |
| 15 | I613 | S42 | Table S42, ImageNet-C Tent: point loss 5 |  | 3.02 | 3.02 | 3.02 | yes |
| 15 | I613 | S42 | Table S42, ImageNet-C Tent: point loss 20 |  | 10.33 | 10.33 | 10.33 | yes |
| 15 | I613 | S42 | Table S42, ImageNet-C Tent: KGA loss 5 |  | 1.35 | 1.39* | **1.39** | yes |
| 15 | I613 | S42 | Table S42, ImageNet-C Tent: KGA loss 20 |  | 1.35 | 1.39* | **1.39** | yes |
| 15 | I613 | S42 | Table S42, ImageNet-C Tent: break-even weight |  | 1.6 | 1.6 | 1.6 | yes |
| 16 | I613 | S42 | Table S42, ImageNet-C EATA: k |  | 107 | 107 | 107 | yes |
| 16 | I613 | S42 | Table S42, ImageNet-C EATA: KGA false A |  | 0 | 0 | 0 | yes |
| 16 | I613 | S42 | Table S42, ImageNet-C EATA: Top-k false A |  | 0 | 0 | 0 | yes |
| 16 | I613 | S42 | Table S42, ImageNet-C EATA: KGA regret |  | 0.31 | 0.31 | 0.31 | yes |
| 16 | I613 | S42 | Table S42, ImageNet-C EATA: Top-k regret |  | 0.25 | 0.22* | **0.22** | yes |
| 16 | I613 | S42 | Table S42, ImageNet-C EATA: point A |  | 132 | 132 | 132 | yes |
| 16 | I613 | S42 | Table S42, ImageNet-C EATA: point false A |  | 2 | 2 | 2 | yes |
| 16 | I613 | S42 | Table S42, ImageNet-C EATA: point loss 1 |  | 0.01 | 0.01 | 0.01 | yes |
| 16 | I613 | S42 | Table S42, ImageNet-C EATA: point loss 5 |  | 0.05 | 0.05 | 0.05 | yes |
| 16 | I613 | S42 | Table S42, ImageNet-C EATA: point loss 20 |  | 0.20 | 0.20 | 0.20 | yes |
| 16 | I613 | S42 | Table S42, ImageNet-C EATA: KGA loss 5 |  | 0.31 | 0.31 | 0.31 | yes |
| 16 | I613 | S42 | Table S42, ImageNet-C EATA: KGA loss 20 |  | 0.31 | 0.31 | 0.31 | yes |
| 16 | I613 | S42 | Table S42, ImageNet-C EATA: break-even weight |  | 32.1 | 32.1 | 32.1 | yes |
| 17 | I613 | S42 | Table S42, ImageNet-C SAR: k |  | 8 | 8 | 8 | yes |
| 17 | I613 | S42 | Table S42, ImageNet-C SAR: KGA false A |  | 2 | 2 | 2 | yes |
| 17 | I613 | S42 | Table S42, ImageNet-C SAR: Top-k false A |  | 0 | 0 | 0 | yes |
| 17 | I613 | S42 | Table S42, ImageNet-C SAR: KGA regret |  | 3.48 | 3.48 | 3.48 | yes |
| 17 | I613 | S42 | Table S42, ImageNet-C SAR: Top-k regret |  | 2.72 | 2.72 | 2.72 | yes |
| 17 | I613 | S42 | Table S42, ImageNet-C SAR: point A |  | 104 | 104 | 104 | yes |
| 17 | I613 | S42 | Table S42, ImageNet-C SAR: point false A |  | 8 | 8 | 8 | yes |
| 17 | I613 | S42 | Table S42, ImageNet-C SAR: point loss 1 |  | 2.09 | 2.09 | 2.09 | yes |
| 17 | I613 | S42 | Table S42, ImageNet-C SAR: point loss 5 |  | 9.19 | 9.19 | 9.19 | yes |
| 17 | I613 | S42 | Table S42, ImageNet-C SAR: point loss 20 |  | 35.79 | 35.79 | 35.79 | yes |
| 17 | I613 | S42 | Table S42, ImageNet-C SAR: KGA loss 5 |  | 5.41 | 5.41 | 5.41 | yes |
| 17 | I613 | S42 | Table S42, ImageNet-C SAR: KGA loss 20 |  | 12.66 | 12.66 | 12.66 | yes |
| 17 | I613 | S42 | Table S42, ImageNet-C SAR: break-even weight |  | 2.1 | 2.1 | 2.1 | yes |

### supp/tab_n10.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 8 | I620 | S56 | CIFAR-10-C Tent, column 2 |  | 0 | 0 | 0 | yes |
| 8 | I620 | S56 | CIFAR-10-C Tent, column 3 |  | 100 | 100 | 100 | yes |
| 8 | I620 | S56 | CIFAR-10-C Tent, column 4 |  | 0.798 | 0.798 | **0.792** | yes |
| 8 | I620 | S56 | CIFAR-10-C Tent, column 5 |  | 12.394 | 12.394 | **12.409** | yes |
| 8 | I620 | S56 | CIFAR-10-C Tent, column 6 |  | 0.179 (32.0) | 0.179 (32.0) | **0.181 (46.0)** | yes |
| 8 | I620 | S56 | CIFAR-10-C Tent, column 7 |  | 0.182 [0.172, 0.197] | 0.182 [0.172, 0.197] | **0.181 [0.166, 0.196]** | yes |
| 8 | I620 | S56 | CIFAR-10-C Tent, column 8 |  | 100.0 | 100.0 | 100.0 | yes |
| 9 | I620 | S56 | CIFAR-10-C EATA, column 2 |  | 0 | 0 | 0 | yes |
| 9 | I620 | S56 | CIFAR-10-C EATA, column 3 |  | 100 | 100 | 100 | yes |
| 9 | I620 | S56 | CIFAR-10-C EATA, column 4 |  | 0.328 | 0.328 | **0.326** | yes |
| 9 | I620 | S56 | CIFAR-10-C EATA, column 5 |  | 13.134 | 13.134 | **13.138** | yes |
| 9 | I620 | S56 | CIFAR-10-C EATA, column 6 |  | 0.160 (62.0) | 0.160 (62.0) | **0.171 (93.0)** | yes |
| 9 | I620 | S56 | CIFAR-10-C EATA, column 7 |  | 0.158 [0.145, 0.171] | 0.158 [0.145, 0.171] | **0.160 [0.149, 0.172]** | yes |
| 9 | I620 | S56 | CIFAR-10-C EATA, column 8 |  | 100.0 | 100.0 | 100.0 | yes |
| 10 | I620 | S56 | CIFAR-10-C SAR, column 2 |  | 0 | 0 | 0 | yes |
| 10 | I620 | S56 | CIFAR-10-C SAR, column 3 |  | 100 | 100 | 100 | yes |
| 10 | I620 | S56 | CIFAR-10-C SAR, column 4 |  | 0.034 | 0.034 | 0.034 | yes |
| 10 | I620 | S56 | CIFAR-10-C SAR, column 5 |  | 14.047 | 14.047 | 14.047 | yes |
| 10 | I620 | S56 | CIFAR-10-C SAR, column 6 |  | 0.166 (8.0) | 0.166 (8.0) | **0.164 (4.0)** | yes |
| 10 | I620 | S56 | CIFAR-10-C SAR, column 7 |  | 0.176 [0.162, 0.190] | 0.176 [0.162, 0.190] | **0.176 [0.162, 0.188]** | yes |
| 10 | I620 | S56 | CIFAR-10-C SAR, column 8 |  | 0.0 | 0.0 | 0.0 | yes |
| 12 | I620 | S56 | ImageNet-C Tent, column 2 |  | 0 | 0 | 0 | yes |
| 12 | I620 | S56 | ImageNet-C Tent, column 3 |  | 400 | 400 | 400 | yes |
| 12 | I620 | S56 | ImageNet-C Tent, column 4 |  | 1.906 | 1.906 | 1.906 | yes |
| 12 | I620 | S56 | ImageNet-C Tent, column 5 |  | 1.446 | 1.446 | 1.446 | yes |
| 12 | I620 | S56 | ImageNet-C Tent, column 6 |  | 1.387 (10.2) | 1.387 (10.2) | 1.387 (10.2) | yes |
| 12 | I620 | S56 | ImageNet-C Tent, column 7 |  | 1.439 [1.344, 1.520] | 1.439 [1.344, 1.520] | 1.439 [1.344, 1.520] | yes |
| 12 | I620 | S56 | ImageNet-C Tent, column 8 |  | 43.0 | 43.0 | 43.0 | yes |
| 13 | I620 | S56 | ImageNet-C EATA, column 2 |  | 99 | 99 | 99 | yes |
| 13 | I620 | S56 | ImageNet-C EATA, column 3 |  | 400 | 400 | 400 | yes |
| 13 | I620 | S56 | ImageNet-C EATA, column 4 |  | 0.010 | 0.010 | 0.010 | yes |
| 13 | I620 | S56 | ImageNet-C EATA, column 5 |  | 3.419 | 3.419 | 3.419 | yes |
| 13 | I620 | S56 | ImageNet-C EATA, column 6 |  | 0.313 (38.2) | 0.313 (38.2) | 0.313 (38.2) | yes |
| 13 | I620 | S56 | ImageNet-C EATA, column 7 |  | 0.342 [0.165, 0.539] | 0.342 [0.165, 0.539] | 0.342 [0.165, 0.539] | yes |
| 13 | I620 | S56 | ImageNet-C EATA, column 8 |  | 0.0 | 0.0 | 0.0 | yes |
| 14 | I620 | S56 | \quad copies together, column 2 |  | 99 | 99 | 99 | yes |
| 14 | I620 | S56 | \quad copies together, column 3 |  | 400 | 400 | 400 | yes |
| 14 | I620 | S56 | \quad copies together, column 4 |  | 0.010 | 0.010 | 0.010 | yes |
| 14 | I620 | S56 | \quad copies together, column 5 |  | 3.419 | 3.419 | 3.419 | yes |
| 14 | I620 | S56 | \quad copies together, column 7 |  | 0.896 [0.419, 1.487] | 0.896 [0.419, 1.487] | 0.896 [0.419, 1.487] | yes |
| 14 | I620 | S56 | \quad copies together, column 8 |  | 0.0 | 0.0 | 0.0 | yes |
| 15 | I620 | S56 | ImageNet-C SAR, column 2 |  | 91 | 91 | 91 | yes |
| 15 | I620 | S56 | ImageNet-C SAR, column 3 |  | 400 | 400 | 400 | yes |
| 15 | I620 | S56 | ImageNet-C SAR, column 4 |  | 5.293 | 5.293 | 5.293 | yes |
| 15 | I620 | S56 | ImageNet-C SAR, column 5 |  | 3.189 | 3.189 | 3.189 | yes |
| 15 | I620 | S56 | ImageNet-C SAR, column 6 |  | 3.482 (99.5) | 3.482 (99.5) | 3.482 (99.5) | yes |
| 15 | I620 | S56 | ImageNet-C SAR, column 7 |  | 2.608 [2.083, 3.187] | 2.608 [2.083, 3.187] | 2.608 [2.083, 3.187] | yes |
| 15 | I620 | S56 | ImageNet-C SAR, column 8 |  | 97.5 | 97.5 | 97.5 | yes |
| 16 | I620 | S56 | \quad copies together, column 2 |  | 91 | 91 | 91 | yes |
| 16 | I620 | S56 | \quad copies together, column 3 |  | 400 | 400 | 400 | yes |
| 16 | I620 | S56 | \quad copies together, column 4 |  | 5.293 | 5.293 | 5.293 | yes |
| 16 | I620 | S56 | \quad copies together, column 5 |  | 3.189 | 3.189 | 3.189 | yes |
| 16 | I620 | S56 | \quad copies together, column 7 |  | 2.885 [2.422, 3.288] | 2.885 [2.422, 3.288] | 2.885 [2.422, 3.288] | yes |
| 16 | I620 | S56 | \quad copies together, column 8 |  | 90.5 | 90.5 | 90.5 | yes |
| 27 | I620 | S56 | CIFAR-10-C Tent, column 2 |  | 1093.6 [1079, 1108] | 1093.6 [1079, 1108] | **1096.1 [1081, 1113]** | yes |
| 27 | I620 | S56 | CIFAR-10-C Tent, column 3 |  | 0.38 [0, 3] | 0.38 [0, 3] | **0.37 [0, 3]** | yes |
| 27 | I620 | S56 | CIFAR-10-C Tent, column 4 |  | 71.0 | 71.0 | 71.0 | yes |
| 27 | I620 | S56 | CIFAR-10-C Tent, column 5 |  | 90.4 [88.6, 91.9] | 90.4 [88.6, 91.9] | **90.4 [88.5, 91.9]** | yes |
| 27 | I620 | S56 | CIFAR-10-C Tent, column 6 |  | 0.038 | 0.038 | 0.038 | yes |
| 27 | I620 | S56 | CIFAR-10-C Tent, column 7 |  | 85.2 | 85.2 | **87.4** | yes |
| 28 | I620 | S56 | CIFAR-10-C EATA, column 2 |  | 1211.9 [1193, 1231] | 1211.9 [1193, 1231] | **1210.8 [1194, 1229]** | yes |
| 28 | I620 | S56 | CIFAR-10-C EATA, column 3 |  | 0.08 [0, 1] | 0.08 [0, 1] | **0.40 [0, 2]** | yes |
| 28 | I620 | S56 | CIFAR-10-C EATA, column 4 |  | 92.0 | 92.0 | **66.0** | yes |
| 28 | I620 | S56 | CIFAR-10-C EATA, column 5 |  | 90.4 [88.9, 91.9] | 90.4 [88.9, 91.9] | **90.4 [88.7, 91.8]** | yes |
| 28 | I620 | S56 | CIFAR-10-C EATA, column 6 |  | 0.026 | 0.026 | **0.027** | yes |
| 28 | I620 | S56 | CIFAR-10-C EATA, column 7 |  | 68.7 | 68.7 | **71.8** | yes |
| 29 | I620 | S56 | CIFAR-10-C SAR, column 2 |  | 1418.2 [1395, 1452] | 1418.2 [1395, 1452] | **1418.1 [1398, 1447]** | yes |
| 29 | I620 | S56 | CIFAR-10-C SAR, column 3 |  | 0.15 [0, 1] | 0.15 [0, 1] | **0.13 [0, 2]** | yes |
| 29 | I620 | S56 | CIFAR-10-C SAR, column 4 |  | 85.0 | 85.0 | **88.0** | yes |
| 29 | I620 | S56 | CIFAR-10-C SAR, column 5 |  | 90.4 [88.5, 91.8] | 90.4 [88.5, 91.8] | **90.4 [88.6, 91.9]** | yes |
| 29 | I620 | S56 | CIFAR-10-C SAR, column 6 |  | 0.030 | 0.030 | 0.030 | yes |
| 29 | I620 | S56 | CIFAR-10-C SAR, column 7 |  | 138.3 | 138.3 | **138.9** | yes |
| 31 | I620 | S56 | ImageNet-C Tent, column 2 |  | 1.6 [0, 7] | 1.6 [0, 7] | 1.6 [0, 7] | yes |
| 31 | I620 | S56 | ImageNet-C Tent, column 3 |  | 0.74 [0, 5] | 0.74 [0, 5] | 0.74 [0, 5] | yes |
| 31 | I620 | S56 | ImageNet-C Tent, column 4 |  | 49.8 | 49.8 | 49.8 | yes |
| 31 | I620 | S56 | ImageNet-C Tent, column 5 |  | 89.9 [80.7, 95.6] | 89.9 [80.7, 95.6] | 89.9 [80.7, 95.6] | yes |
| 31 | I620 | S56 | ImageNet-C Tent, column 6 |  | 1.194 | 1.194 | 1.194 | yes |
| 31 | I620 | S56 | ImageNet-C Tent, column 7 |  | 25.9 | 25.9 | 25.9 | yes |
| 32 | I620 | S56 | ImageNet-C EATA, column 2 |  | 105.2 [88, 120] | 105.2 [88, 120] | 105.2 [88, 120] | yes |
| 32 | I620 | S56 | ImageNet-C EATA, column 3 |  | 0.68 [0, 3] | 0.68 [0, 3] | 0.68 [0, 3] | yes |
| 32 | I620 | S56 | ImageNet-C EATA, column 4 |  | 50.2 | 50.2 | 50.2 | yes |
| 32 | I620 | S56 | ImageNet-C EATA, column 5 |  | 93.1 [85.2, 98.5] | 93.1 [85.2, 98.5] | 93.1 [85.2, 98.5] | yes |
| 32 | I620 | S56 | ImageNet-C EATA, column 6 |  | 0.009 | 0.009 | 0.009 | yes |
| 32 | I620 | S56 | ImageNet-C EATA, column 7 |  | 2.3 | 2.3 | 2.3 | yes |
| 33 | I620 | S56 | \quad copies together, column 2 |  | 84.7 [52, 109] | 84.7 [52, 109] | 84.7 [52, 109] | yes |
| 33 | I620 | S56 | \quad copies together, column 3 |  | 0.38 [0, 3] | 0.38 [0, 3] | 0.38 [0, 3] | yes |
| 33 | I620 | S56 | \quad copies together, column 4 |  | 68.2 | 68.2 | 68.2 | yes |
| 33 | I620 | S56 | \quad copies together, column 5 |  | 83.2 [67.4, 94.8] | 83.2 [67.4, 94.8] | 83.2 [67.4, 94.8] | yes |
| 33 | I620 | S56 | \quad copies together, column 6 |  | 0.012 | 0.012 | 0.012 | yes |
| 33 | I620 | S56 | \quad copies together, column 7 |  | 2.4 | 2.4 | 2.4 | yes |
| 34 | I620 | S56 | ImageNet-C SAR, column 2 |  | 21.3 [3, 50] | 21.3 [3, 50] | 21.3 [3, 50] | yes |
| 34 | I620 | S56 | ImageNet-C SAR, column 3 |  | 0.65 [0, 4] | 0.65 [0, 4] | 0.65 [0, 4] | yes |
| 34 | I620 | S56 | ImageNet-C SAR, column 4 |  | 49.8 | 49.8 | 49.8 | yes |
| 34 | I620 | S56 | ImageNet-C SAR, column 5 |  | 91.1 [85.2, 95.6] | 91.1 [85.2, 95.6] | 91.1 [85.2, 95.6] | yes |
| 34 | I620 | S56 | ImageNet-C SAR, column 6 |  | 1.692 | 1.692 | 1.692 | yes |
| 34 | I620 | S56 | ImageNet-C SAR, column 7 |  | 7.1 | 7.1 | 7.1 | yes |
| 35 | I620 | S56 | \quad copies together, column 2 |  | 11.2 [0, 30] | 11.2 [0, 30] | 11.2 [0, 30] | yes |
| 35 | I620 | S56 | \quad copies together, column 3 |  | 0.32 [0, 3] | 0.32 [0, 3] | 0.32 [0, 3] | yes |
| 35 | I620 | S56 | \quad copies together, column 4 |  | 72.5 | 72.5 | 72.5 | yes |
| 35 | I620 | S56 | \quad copies together, column 5 |  | 87.0 [73.3, 95.6] | 87.0 [73.3, 95.6] | 87.0 [73.3, 95.6] | yes |
| 35 | I620 | S56 | \quad copies together, column 6 |  | 2.137 | 2.137 | 2.137 | yes |
| 35 | I620 | S56 | \quad copies together, column 7 |  | 6.7 | 6.7 | 6.7 | yes |
| 46 | I620 | S56 | CIFAR-10-C Tent, column 2 |  | $+12.211$ [$+10.764$, $+13.691$] | $+12.211$ [$+10.764$, $+13.691$] | **$+12.228$ [$+10.782$, $+13.707$]** | yes |
| 46 | I620 | S56 | CIFAR-10-C Tent, column 3 |  | $+12.211$ [$+6.310$, $+17.762$] | $+12.211$ [$+6.310$, $+17.762$] | **$+12.228$ [$+6.331$, $+17.774$]** | yes |
| 46 | I620 | S56 | CIFAR-10-C Tent, column 4 |  | $+0.615$ [$+0.467$, $+0.772$] | $+0.615$ [$+0.467$, $+0.772$] | **$+0.610$ [$+0.463$, $+0.766$]** | yes |
| 46 | I620 | S56 | CIFAR-10-C Tent, column 5 |  | $+0.615$ [$+0.226$, $+0.954$] | $+0.615$ [$+0.226$, $+0.954$] | **$+0.610$ [$+0.223$, $+0.946$]** | yes |
| 47 | I620 | S56 | CIFAR-10-C EATA, column 2 |  | $+12.975$ [$+11.475$, $+14.498$] | $+12.975$ [$+11.475$, $+14.498$] | **$+12.978$ [$+11.477$, $+14.500$]** | yes |
| 47 | I620 | S56 | CIFAR-10-C EATA, column 3 |  | $+12.975$ [$+6.907$, $+18.748$] | $+12.975$ [$+6.907$, $+18.748$] | **$+12.978$ [$+6.909$, $+18.747$]** | yes |
| 47 | I620 | S56 | CIFAR-10-C EATA, column 4 |  | $+0.169$ [$+0.089$, $+0.254$] | $+0.169$ [$+0.089$, $+0.254$] | **$+0.166$ [$+0.086$, $+0.250$]** | yes |
| 47 | I620 | S56 | CIFAR-10-C EATA, column 5 |  | $+0.169$ [$-0.122$, $+0.438$] | $+0.169$ [$-0.122$, $+0.438$] | **$+0.166$ [$-0.127$, $+0.435$]** | yes |
| 48 | I620 | S56 | CIFAR-10-C SAR, column 2 |  | $+13.872$ [$+12.340$, $+15.429$] | $+13.872$ [$+12.340$, $+15.429$] | $+13.872$ [$+12.340$, $+15.429$] | yes |
| 48 | I620 | S56 | CIFAR-10-C SAR, column 3 |  | $+13.872$ [$+7.977$, $+19.685$] | $+13.872$ [$+7.977$, $+19.685$] | **$+13.872$ [$+7.976$, $+19.686$]** | yes |
| 48 | I620 | S56 | CIFAR-10-C SAR, column 4 |  | $-0.142$ [$-0.170$, $-0.115$] | $-0.142$ [$-0.170$, $-0.115$] | $-0.142$ [$-0.170$, $-0.115$] | yes |
| 48 | I620 | S56 | CIFAR-10-C SAR, column 5 |  | $-0.142$ [$-0.286$, $-0.025$] | $-0.142$ [$-0.286$, $-0.025$] | **$-0.142$ [$-0.287$, $-0.025$]** | yes |
| 50 | I620 | S56 | ImageNet-C Tent, column 2 |  | $+0.007$ [$-0.029$, $+0.046$] | $+0.007$ [$-0.029$, $+0.046$] | $+0.007$ [$-0.029$, $+0.046$] | yes |
| 50 | I620 | S56 | ImageNet-C Tent, column 3 |  | $+0.007$ [$-0.035$, $+0.049$] | $+0.007$ [$-0.035$, $+0.049$] | $+0.007$ [$-0.035$, $+0.049$] | yes |
| 50 | I620 | S56 | ImageNet-C Tent, column 4 |  | $+0.467$ [$-0.909$, $+1.806$] | $+0.467$ [$-0.909$, $+1.806$] | $+0.467$ [$-0.909$, $+1.806$] | yes |
| 50 | I620 | S56 | ImageNet-C Tent, column 5 |  | $+0.467$ [$-1.400$, $+2.122$] | $+0.467$ [$-1.400$, $+2.122$] | $+0.467$ [$-1.400$, $+2.122$] | yes |
| 51 | I620 | S56 | ImageNet-C EATA, column 3 |  | $+3.076$ [$+1.670$, $+4.583$] | $+3.076$ [$+1.670$, $+4.583$] | $+3.076$ [$+1.670$, $+4.583$] | yes |
| 51 | I620 | S56 | ImageNet-C EATA, column 5 |  | $-0.333$ [$-0.474$, $-0.210$] | $-0.333$ [$-0.474$, $-0.210$] | $-0.333$ [$-0.474$, $-0.210$] | yes |
| 52 | I620 | S56 | \quad copies together, column 3 |  | $+2.523$ [$+1.295$, $+3.867$] | $+2.523$ [$+1.295$, $+3.867$] | $+2.523$ [$+1.295$, $+3.867$] | yes |
| 52 | I620 | S56 | \quad copies together, column 5 |  | $-0.887$ [$-1.075$, $-0.691$] | $-0.887$ [$-1.075$, $-0.691$] | $-0.887$ [$-1.075$, $-0.691$] | yes |
| 53 | I620 | S56 | ImageNet-C SAR, column 3 |  | $+0.582$ [$+0.039$, $+1.159$] | $+0.582$ [$+0.039$, $+1.159$] | $+0.582$ [$+0.039$, $+1.159$] | yes |
| 53 | I620 | S56 | ImageNet-C SAR, column 5 |  | $+2.686$ [$-1.593$, $+7.163$] | $+2.686$ [$-1.593$, $+7.163$] | $+2.686$ [$-1.593$, $+7.163$] | yes |
| 54 | I620 | S56 | \quad copies together, column 3 |  | $+0.305$ [$+0.019$, $+0.605$] | $+0.305$ [$+0.019$, $+0.605$] | $+0.305$ [$+0.019$, $+0.605$] | yes |
| 54 | I620 | S56 | \quad copies together, column 5 |  | $+2.409$ [$-2.108$, $+7.114$] | $+2.409$ [$-2.108$, $+7.114$] | $+2.409$ [$-2.108$, $+7.114$] | yes |

### supp/tab_n11.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
|  | I621 | S58 | cells without benefit |  | 721 | 721 | **719** | yes |
|  | I621 | S58 | Tent, Always adapt, column 2 |  | 0.798 | 0.798 | **0.792** | yes |
|  | I621 | S58 | Tent, Always adapt, column 3 |  | 2160/0/0 | 2160/0/0 | 2160/0/0 | yes |
|  | I621 | S58 | Tent, Always adapt, column 4 |  | 721 | 721 | **719** | yes |
|  | I621 | S58 | Tent, Always adapt, column 5 |  | 0 | 0 | 0 | yes |
|  | I621 | S58 | Tent, Always adapt, column 6 |  | $+0.618$ [$+0.231$, $+0.954$] | $+0.618$ [$+0.231$, $+0.954$] | **$+0.611$ [$+0.219$, $+0.946$]** | yes |
|  | I621 | S58 | Tent, Always freeze, column 2 |  | 12.394 | 12.394 | **12.409** | yes |
|  | I621 | S58 | Tent, Always freeze, column 3 |  | 0/2160/0 | 0/2160/0 | 0/2160/0 | yes |
|  | I621 | S58 | Tent, Always freeze, column 4 |  | 0 | 0 | 0 | yes |
|  | I621 | S58 | Tent, Always freeze, column 5 |  | 1446 | 1446 | **1448** | yes |
|  | I621 | S58 | Tent, Always freeze, column 6 |  | $+12.214$ [$+6.251$, $+17.767$] | $+12.214$ [$+6.251$, $+17.767$] | **$+12.229$ [$+6.274$, $+17.773$]** | yes |
|  | I621 | S58 | Tent, Confidence gate, column 2 |  | 0.795 | 0.795 | **0.791** | yes |
|  | I621 | S58 | Tent, Confidence gate, column 3 |  | 1834/326/0 | 1834/326/0 | **1833/327/0** | yes |
|  | I621 | S58 | Tent, Confidence gate, column 4 |  | 541 | 541 | **540** | yes |
|  | I621 | S58 | Tent, Confidence gate, column 5 |  | 151 | 151 | **153** | yes |
|  | I621 | S58 | Tent, Confidence gate, column 6 |  | $+0.616$ [$+0.253$, $+0.891$] | $+0.616$ [$+0.253$, $+0.891$] | **$+0.611$ [$+0.244$, $+0.884$]** | yes |
|  | I621 | S58 | Tent, Entropy gate, column 2 |  | 0.812 | 0.812 | **0.806** | yes |
|  | I621 | S58 | Tent, Entropy gate, column 3 |  | 1812/348/0 | 1812/348/0 | 1812/348/0 | yes |
|  | I621 | S58 | Tent, Entropy gate, column 4 |  | 537 | 537 | **536** | yes |
|  | I621 | S58 | Tent, Entropy gate, column 5 |  | 169 | 169 | **170** | yes |
|  | I621 | S58 | Tent, Entropy gate, column 6 |  | $+0.632$ [$+0.273$, $+0.896$] | $+0.632$ [$+0.273$, $+0.896$] | **$+0.625$ [$+0.261$, $+0.891$]** | yes |
|  | I621 | S58 | Tent, Drift gate, column 2 |  | 12.394 | 12.394 | **12.409** | yes |
|  | I621 | S58 | Tent, Drift gate, column 3 |  | 0/2160/0 | 0/2160/0 | 0/2160/0 | yes |
|  | I621 | S58 | Tent, Drift gate, column 4 |  | 0 | 0 | 0 | yes |
|  | I621 | S58 | Tent, Drift gate, column 5 |  | 1446 | 1446 | **1448** | yes |
|  | I621 | S58 | Tent, Drift gate, column 6 |  | $+12.214$ [$+6.251$, $+17.767$] | $+12.214$ [$+6.251$, $+17.767$] | **$+12.229$ [$+6.274$, $+17.773$]** | yes |
|  | I621 | S58 | Tent, ATC-style gate, column 2 |  | 0.350 | 0.350 | **0.385** | yes |
|  | I621 | S58 | Tent, ATC-style gate, column 3 |  | 1467/693/0 | 1467/693/0 | **1445/715/0** | yes |
|  | I621 | S58 | Tent, ATC-style gate, column 4 |  | 240 | 240 | **238** | yes |
|  | I621 | S58 | Tent, ATC-style gate, column 5 |  | 218 | 218 | **240** | yes |
|  | I621 | S58 | Tent, ATC-style gate, column 6 |  | $+0.171$ [$+0.011$, $+0.355$] | $+0.171$ [$+0.011$, $+0.355$] | **$+0.205$ [$+0.055$, $+0.396$]** | yes |
|  | I621 | S58 | Tent, Point rule, column 2 |  | 0.036 | 0.036 | **0.038** | yes |
|  | I621 | S58 | Tent, Point rule, column 3 |  | 1471/689/0 | 1471/689/0 | **1467/693/0** | yes |
|  | I621 | S58 | Tent, Point rule, column 4 |  | 88 | 88 | **90** | yes |
|  | I621 | S58 | Tent, Point rule, column 5 |  | 59 | 59 | **67** | yes |
|  | I621 | S58 | Tent, Point rule, column 6 |  | $-0.144$ [$-0.314$, $-0.017$] | $-0.144$ [$-0.314$, $-0.017$] | **$-0.143$ [$-0.309$, $-0.013$]** | yes |
|  | I621 | S58 | Tent, Median-radius margin gate, column 2 |  | 0.184 | 0.184 | **0.178** | yes |
|  | I621 | S58 | Tent, Median-radius margin gate, column 3 |  | 1090/328/742 | 1090/328/742 | **1096/331/733** | yes |
|  | I621 | S58 | Tent, Median-radius margin gate, column 4 |  | 0 | 0 | 0 | yes |
|  | I621 | S58 | Tent, Median-radius margin gate, column 5 |  | 1 | 1 | **2** | yes |
|  | I621 | S58 | Tent, Median-radius margin gate, column 6 |  | $+0.005$ [0.000, $+0.014$] | $+0.005$ [0.000, $+0.014$] | **$-0.002$ [$-0.006$, 0.000]** | yes |
|  | I621 | S58 | Tent, KGA, column 2 |  | 0.179 | 0.179 | **0.181** | yes |
|  | I621 | S58 | Tent, KGA, column 3 |  | 1094/334/732 | 1094/334/732 | **1094/328/738** | yes |
|  | I621 | S58 | Tent, KGA, column 4 |  | 0 | 0 | 0 | yes |
|  | I621 | S58 | Tent, KGA, column 5 |  | 0 | 0 | **1** | yes |
|  | I621 | S58 | Tent, \textit{Drift gate, KGA's folds}, column 2 |  | \textit{12.394} | \textit{12.394} | **\textit{12.410}** | yes |
|  | I621 | S58 | Tent, \textit{Drift gate, KGA's folds}, column 3 |  | \textit{4/2156/0} | \textit{4/2156/0} | \textit{4/2156/0} | yes |
|  | I621 | S58 | Tent, \textit{Drift gate, KGA's folds}, column 4 |  | \textit{4} | \textit{4} | \textit{4} | yes |
|  | I621 | S58 | Tent, \textit{Drift gate, KGA's folds}, column 5 |  | \textit{1446} | \textit{1446} | **\textit{1448}** | yes |
|  | I621 | S58 | Tent, \textit{Drift gate, KGA's folds}, column 6 |  | \textit{$+12.215$ [$+6.253$, $+17.768$]} | \textit{$+12.215$ [$+6.253$, $+17.768$]} | **\textit{$+12.230$ [$+6.275$, $+17.773$]}** | yes |
|  | I621 | S58 | Tent, \textit{ATC-style gate, KGA's folds}, column 2 |  | \textit{0.326} | \textit{0.326} | **\textit{0.328}** | yes |
|  | I621 | S58 | Tent, \textit{ATC-style gate, KGA's folds}, column 3 |  | \textit{1448/712/0} | \textit{1448/712/0} | **\textit{1447/713/0}** | yes |
|  | I621 | S58 | Tent, \textit{ATC-style gate, KGA's folds}, column 4 |  | \textit{222} | \textit{222} | **\textit{223}** | yes |
|  | I621 | S58 | Tent, \textit{ATC-style gate, KGA's folds}, column 5 |  | \textit{219} | \textit{219} | **\textit{223}** | yes |
|  | I621 | S58 | Tent, \textit{ATC-style gate, KGA's folds}, column 6 |  | \textit{$+0.146$ [$+0.017$, $+0.288$]} | \textit{$+0.146$ [$+0.017$, $+0.288$]} | **\textit{$+0.147$ [$+0.009$, $+0.303$]}** | yes |
|  | I621 | S58 | cells without benefit |  | 559 | 559 | **556** | yes |
|  | I621 | S58 | EATA, Always adapt, column 2 |  | 0.328 | 0.328 | **0.326** | yes |
|  | I621 | S58 | EATA, Always adapt, column 3 |  | 2160/0/0 | 2160/0/0 | 2160/0/0 | yes |
|  | I621 | S58 | EATA, Always adapt, column 4 |  | 559 | 559 | **556** | yes |
|  | I621 | S58 | EATA, Always adapt, column 5 |  | 0 | 0 | 0 | yes |
|  | I621 | S58 | EATA, Always adapt, column 6 |  | $+0.167$ [$-0.129$, $+0.438$] | $+0.167$ [$-0.129$, $+0.438$] | **$+0.156$ [$-0.157$, $+0.435$]** | yes |
|  | I621 | S58 | EATA, Always freeze, column 2 |  | 13.134 | 13.134 | **13.138** | yes |
|  | I621 | S58 | EATA, Always freeze, column 3 |  | 0/2160/0 | 0/2160/0 | 0/2160/0 | yes |
|  | I621 | S58 | EATA, Always freeze, column 4 |  | 0 | 0 | 0 | yes |
|  | I621 | S58 | EATA, Always freeze, column 5 |  | 1621 | 1621 | **1622** | yes |
|  | I621 | S58 | EATA, Always freeze, column 6 |  | $+12.973$ [$+6.898$, $+18.748$] | $+12.973$ [$+6.898$, $+18.748$] | **$+12.967$ [$+6.879$, $+18.746$]** | yes |
|  | I621 | S58 | EATA, Confidence gate, column 2 |  | 0.270 | 0.270 | **0.268** | yes |
|  | I621 | S58 | EATA, Confidence gate, column 3 |  | 1613/547/0 | 1613/547/0 | 1613/547/0 | yes |
|  | I621 | S58 | EATA, Confidence gate, column 4 |  | 243 | 243 | **244** | yes |
|  | I621 | S58 | EATA, Confidence gate, column 5 |  | 244 | 244 | **247** | yes |
|  | I621 | S58 | EATA, Confidence gate, column 6 |  | $+0.109$ [$-0.048$, $+0.241$] | $+0.109$ [$-0.048$, $+0.241$] | **$+0.098$ [$-0.075$, $+0.236$]** | yes |
|  | I621 | S58 | EATA, Entropy gate, column 2 |  | 0.301 | 0.301 | 0.301 | yes |
|  | I621 | S58 | EATA, Entropy gate, column 3 |  | 1587/573/0 | 1587/573/0 | **1588/572/0** | yes |
|  | I621 | S58 | EATA, Entropy gate, column 4 |  | 240 | 240 | **242** | yes |
|  | I621 | S58 | EATA, Entropy gate, column 5 |  | 268 | 268 | **272** | yes |
|  | I621 | S58 | EATA, Entropy gate, column 6 |  | $+0.140$ [$-0.004$, $+0.255$] | $+0.140$ [$-0.004$, $+0.255$] | **$+0.130$ [$-0.032$, $+0.255$]** | yes |
|  | I621 | S58 | EATA, Drift gate, column 2 |  | 13.134 | 13.134 | **13.138** | yes |
|  | I621 | S58 | EATA, Drift gate, column 3 |  | 0/2160/0 | 0/2160/0 | 0/2160/0 | yes |
|  | I621 | S58 | EATA, Drift gate, column 4 |  | 0 | 0 | 0 | yes |
|  | I621 | S58 | EATA, Drift gate, column 5 |  | 1621 | 1621 | **1622** | yes |
|  | I621 | S58 | EATA, Drift gate, column 6 |  | $+12.973$ [$+6.898$, $+18.748$] | $+12.973$ [$+6.898$, $+18.748$] | **$+12.967$ [$+6.879$, $+18.746$]** | yes |
|  | I621 | S58 | EATA, ATC-style gate, column 2 |  | 0.198 | 0.198 | **0.207** | yes |
|  | I621 | S58 | EATA, ATC-style gate, column 3 |  | 1443/717/0 | 1443/717/0 | **1447/713/0** | yes |
|  | I621 | S58 | EATA, ATC-style gate, column 4 |  | 113 | 113 | **121** | yes |
|  | I621 | S58 | EATA, ATC-style gate, column 5 |  | 287 | 287 | **294** | yes |
|  | I621 | S58 | EATA, ATC-style gate, column 6 |  | $+0.038$ [$-0.060$, $+0.107$] | $+0.038$ [$-0.060$, $+0.107$] | **$+0.036$ [$-0.073$, $+0.109$]** | yes |
|  | I621 | S58 | EATA, Point rule, column 2 |  | 0.027 | 0.027 | 0.027 | yes |
|  | I621 | S58 | EATA, Point rule, column 3 |  | 1590/570/0 | 1590/570/0 | **1584/576/0** | yes |
|  | I621 | S58 | EATA, Point rule, column 4 |  | 70 | 70 | **67** | yes |
|  | I621 | S58 | EATA, Point rule, column 5 |  | 91 | 91 | **98** | yes |
|  | I621 | S58 | EATA, Point rule, column 6 |  | $-0.133$ [$-0.320$, $-0.016$] | $-0.133$ [$-0.320$, $-0.016$] | **$-0.144$ [$-0.345$, $-0.018$]** | yes |
|  | I621 | S58 | EATA, Median-radius margin gate, column 2 |  | 0.160 | 0.160 | **0.169** | yes |
|  | I621 | S58 | EATA, Median-radius margin gate, column 3 |  | 1207/123/830 | 1207/123/830 | **1198/111/851** | yes |
|  | I621 | S58 | EATA, Median-radius margin gate, column 4 |  | 0 | 0 | 0 | yes |
|  | I621 | S58 | EATA, Median-radius margin gate, column 5 |  | 1 | 1 | 1 | yes |
|  | I621 | S58 | EATA, Median-radius margin gate, column 6 |  | $-0.001$ [$-0.001$, 0.000] | $-0.001$ [$-0.001$, 0.000] | **$-0.002$ [$-0.005$, 0.000]** | yes |
|  | I621 | S58 | EATA, KGA, column 2 |  | 0.160 | 0.160 | **0.171** | yes |
|  | I621 | S58 | EATA, KGA, column 3 |  | 1207/118/835 | 1207/118/835 | **1199/107/854** | yes |
|  | I621 | S58 | EATA, KGA, column 4 |  | 0 | 0 | 0 | yes |
|  | I621 | S58 | EATA, KGA, column 5 |  | 1 | 1 | 1 | yes |
|  | I621 | S58 | EATA, \textit{Drift gate, KGA's folds}, column 2 |  | \textit{13.135} | \textit{13.135} | **\textit{13.139}** | yes |
|  | I621 | S58 | EATA, \textit{Drift gate, KGA's folds}, column 3 |  | \textit{1/2159/0} | \textit{1/2159/0} | \textit{1/2159/0} | yes |
|  | I621 | S58 | EATA, \textit{Drift gate, KGA's folds}, column 4 |  | \textit{1} | \textit{1} | \textit{1} | yes |
|  | I621 | S58 | EATA, \textit{Drift gate, KGA's folds}, column 5 |  | \textit{1621} | \textit{1621} | **\textit{1622}** | yes |
|  | I621 | S58 | EATA, \textit{Drift gate, KGA's folds}, column 6 |  | \textit{$+12.974$ [$+6.898$, $+18.749$]} | \textit{$+12.974$ [$+6.898$, $+18.749$]} | **\textit{$+12.968$ [$+6.880$, $+18.746$]}** | yes |
|  | I621 | S58 | EATA, \textit{ATC-style gate, KGA's folds}, column 2 |  | \textit{0.206} | \textit{0.206} | **\textit{0.209}** | yes |
|  | I621 | S58 | EATA, \textit{ATC-style gate, KGA's folds}, column 3 |  | \textit{1446/714/0} | \textit{1446/714/0} | **\textit{1452/708/0}** | yes |
|  | I621 | S58 | EATA, \textit{ATC-style gate, KGA's folds}, column 4 |  | \textit{125} | \textit{125} | **\textit{128}** | yes |
|  | I621 | S58 | EATA, \textit{ATC-style gate, KGA's folds}, column 5 |  | \textit{296} | \textit{296} | \textit{296} | yes |
|  | I621 | S58 | EATA, \textit{ATC-style gate, KGA's folds}, column 6 |  | \textit{$+0.046$ [$-0.040$, $+0.106$]} | \textit{$+0.046$ [$-0.040$, $+0.106$]} | **\textit{$+0.038$ [$-0.059$, $+0.107$]}** | yes |
|  | I621 | S58 | cells without benefit |  | 224 | 224 | 224 | yes |
|  | I621 | S58 | SAR, Always adapt, column 2 |  | 0.034 | 0.034 | 0.034 | yes |
|  | I621 | S58 | SAR, Always adapt, column 3 |  | 2160/0/0 | 2160/0/0 | 2160/0/0 | yes |
|  | I621 | S58 | SAR, Always adapt, column 4 |  | 224 | 224 | 224 | yes |
|  | I621 | S58 | SAR, Always adapt, column 5 |  | 0 | 0 | 0 | yes |
|  | I621 | S58 | SAR, Always adapt, column 6 |  | $-0.133$ [$-0.273$, $-0.016$] | $-0.133$ [$-0.273$, $-0.016$] | **$-0.131$ [$-0.272$, $-0.014$]** | yes |
|  | I621 | S58 | SAR, Always freeze, column 2 |  | 14.047 | 14.047 | 14.047 | yes |
|  | I621 | S58 | SAR, Always freeze, column 3 |  | 0/2160/0 | 0/2160/0 | 0/2160/0 | yes |
|  | I621 | S58 | SAR, Always freeze, column 4 |  | 0 | 0 | 0 | yes |
|  | I621 | S58 | SAR, Always freeze, column 5 |  | 1953 | 1953 | 1953 | yes |
|  | I621 | S58 | SAR, Always freeze, column 6 |  | $+13.881$ [$+7.923$, $+19.685$] | $+13.881$ [$+7.923$, $+19.685$] | **$+13.883$ [$+7.924$, $+19.687$]** | yes |
|  | I621 | S58 | SAR, Confidence gate, column 2 |  | 0.382 | 0.382 | 0.382 | yes |
|  | I621 | S58 | SAR, Confidence gate, column 3 |  | 1224/936/0 | 1224/936/0 | 1224/936/0 | yes |
|  | I621 | S58 | SAR, Confidence gate, column 4 |  | 0 | 0 | 0 | yes |
|  | I621 | S58 | SAR, Confidence gate, column 5 |  | 729 | 729 | 729 | yes |
|  | I621 | S58 | SAR, Confidence gate, column 6 |  | $+0.216$ [$+0.008$, $+0.495$] | $+0.216$ [$+0.008$, $+0.495$] | **$+0.218$ [$+0.008$, $+0.501$]** | yes |
|  | I621 | S58 | SAR, Entropy gate, column 2 |  | 0.571 | 0.571 | 0.571 | yes |
|  | I621 | S58 | SAR, Entropy gate, column 3 |  | 1139/1021/0 | 1139/1021/0 | 1139/1021/0 | yes |
|  | I621 | S58 | SAR, Entropy gate, column 4 |  | 0 | 0 | 0 | yes |
|  | I621 | S58 | SAR, Entropy gate, column 5 |  | 814 | 814 | 814 | yes |
|  | I621 | S58 | SAR, Entropy gate, column 6 |  | $+0.405$ [$+0.008$, $+0.821$] | $+0.405$ [$+0.008$, $+0.821$] | **$+0.407$ [$+0.008$, $+0.826$]** | yes |
|  | I621 | S58 | SAR, Drift gate, column 2 |  | 10.559 | 10.559 | 10.559 | yes |
|  | I621 | S58 | SAR, Drift gate, column 3 |  | 900/1260/0 | 900/1260/0 | 900/1260/0 | yes |
|  | I621 | S58 | SAR, Drift gate, column 4 |  | 221 | 221 | 221 | yes |
|  | I621 | S58 | SAR, Drift gate, column 5 |  | 1258 | 1258 | 1258 | yes |
|  | I621 | S58 | SAR, Drift gate, column 6 |  | $+10.393$ [$+2.977$, $+18.385$] | $+10.393$ [$+2.977$, $+18.385$] | **$+10.395$ [$+2.978$, $+18.384$]** | yes |
|  | I621 | S58 | SAR, ATC-style gate, column 2 |  | 0.881 | 0.881 | **0.869** | yes |
|  | I621 | S58 | SAR, ATC-style gate, column 3 |  | 1081/1079/0 | 1081/1079/0 | **1088/1072/0** | yes |
|  | I621 | S58 | SAR, ATC-style gate, column 4 |  | 0 | 0 | 0 | yes |
|  | I621 | S58 | SAR, ATC-style gate, column 5 |  | 872 | 872 | **865** | yes |
|  | I621 | S58 | SAR, ATC-style gate, column 6 |  | $+0.715$ [$+0.008$, $+1.484$] | $+0.715$ [$+0.008$, $+1.484$] | **$+0.705$ [$+0.008$, $+1.474$]** | yes |
|  | I621 | S58 | SAR, Point rule, column 2 |  | 0.029 | 0.029 | **0.030** | yes |
|  | I621 | S58 | SAR, Point rule, column 3 |  | 2010/150/0 | 2010/150/0 | **2001/159/0** | yes |
|  | I621 | S58 | SAR, Point rule, column 4 |  | 142 | 142 | **137** | yes |
|  | I621 | S58 | SAR, Point rule, column 5 |  | 78 | 78 | **82** | yes |
|  | I621 | S58 | SAR, Point rule, column 6 |  | $-0.137$ [$-0.278$, $-0.020$] | $-0.137$ [$-0.278$, $-0.020$] | **$-0.135$ [$-0.275$, $-0.019$]** | yes |
|  | I621 | S58 | SAR, Median-radius margin gate, column 2 |  | 0.164 | 0.164 | 0.164 | yes |
|  | I621 | S58 | SAR, Median-radius margin gate, column 3 |  | 1433/0/727 | 1433/0/727 | **1430/0/730** | yes |
|  | I621 | S58 | SAR, Median-radius margin gate, column 4 |  | 0 | 0 | 0 | yes |
|  | I621 | S58 | SAR, Median-radius margin gate, column 5 |  | 0 | 0 | 0 | yes |
|  | I621 | S58 | SAR, Median-radius margin gate, column 6 |  | $-0.002$ [$-0.012$, $+0.004$] | $-0.002$ [$-0.012$, $+0.004$] | **0.000 [$-0.006$, $+0.005$]** | yes |
|  | I621 | S58 | SAR, KGA, column 2 |  | 0.166 | 0.166 | **0.164** | yes |
|  | I621 | S58 | SAR, KGA, column 3 |  | 1430/0/730 | 1430/0/730 | **1432/0/728** | yes |
|  | I621 | S58 | SAR, KGA, column 4 |  | 1 | 1 | 1 | yes |
|  | I621 | S58 | SAR, KGA, column 5 |  | 0 | 0 | 0 | yes |
|  | I621 | S58 | SAR, \textit{Drift gate, KGA's folds}, column 2 |  | \textit{5.622} | \textit{5.622} | \textit{5.622} | yes |
|  | I621 | S58 | SAR, \textit{Drift gate, KGA's folds}, column 3 |  | \textit{1294/866/0} | \textit{1294/866/0} | \textit{1294/866/0} | yes |
|  | I621 | S58 | SAR, \textit{Drift gate, KGA's folds}, column 4 |  | \textit{139} | \textit{139} | \textit{139} | yes |
|  | I621 | S58 | SAR, \textit{Drift gate, KGA's folds}, column 5 |  | \textit{785} | \textit{785} | \textit{785} | yes |
|  | I621 | S58 | SAR, \textit{Drift gate, KGA's folds}, column 6 |  | \textit{$+5.456$ [$+3.166$, $+7.745$]} | \textit{$+5.456$ [$+3.166$, $+7.745$]} | **\textit{$+5.458$ [$+3.169$, $+7.747$]}** | yes |
|  | I621 | S58 | SAR, \textit{ATC-style gate, KGA's folds}, column 2 |  | \textit{0.506} | \textit{0.506} | \textit{0.506} | yes |
|  | I621 | S58 | SAR, \textit{ATC-style gate, KGA's folds}, column 3 |  | \textit{1174/986/0} | \textit{1174/986/0} | \textit{1174/986/0} | yes |
|  | I621 | S58 | SAR, \textit{ATC-style gate, KGA's folds}, column 4 |  | \textit{0} | \textit{0} | \textit{0} | yes |
|  | I621 | S58 | SAR, \textit{ATC-style gate, KGA's folds}, column 5 |  | \textit{779} | \textit{779} | \textit{779} | yes |
|  | I621 | S58 | SAR, \textit{ATC-style gate, KGA's folds}, column 6 |  | \textit{$+0.340$ [$+0.008$, $+0.722$]} | \textit{$+0.340$ [$+0.008$, $+0.722$]} | **\textit{$+0.341$ [$+0.008$, $+0.727$]}** | yes |

### supp/tab_n14.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 8 | I622 | S61 | Tent (2,160 cells, 6 types) KGA, D1: random cells, column 2 |  | 0.179 | 0.179 | **0.181** | yes |
| 8 | I622 | S61 | Tent (2,160 cells, 6 types) KGA, D1: random cells, column 3 |  | 1094/334/732 | 1094/334/732 | **1094/328/738** | yes |
| 8 | I622 | S61 | Tent (2,160 cells, 6 types) KGA, D1: random cells, column 4 |  | 0 | 0 | 0 | yes |
| 8 | I622 | S61 | Tent (2,160 cells, 6 types) KGA, D1: random cells, column 5 |  | 90.5 | 90.5 | **90.9** | yes |
| 8 | I622 | S61 | Tent (2,160 cells, 6 types) KGA, D1: random cells, column 6 |  | 81.1--96.1 | 81.1--96.1 | **80.8--96.1** | yes |
| 9 | I622 | S61 | Tent (2,160 cells, 6 types) KGA, D2: radius from seen types, column 2 |  | 0.213 | 0.213 | **0.222** | yes |
| 9 | I622 | S61 | Tent (2,160 cells, 6 types) KGA, D2: radius from seen types, column 3 |  | 1079/314/767 | 1079/314/767 | **1076/306/778** | yes |
| 9 | I622 | S61 | Tent (2,160 cells, 6 types) KGA, D2: radius from seen types, column 4 |  | 3 | 3 | **4** | yes |
| 9 | I622 | S61 | Tent (2,160 cells, 6 types) KGA, D2: radius from seen types, column 5 |  | 65.4 | 65.4 | **65.0** | yes |
| 9 | I622 | S61 | Tent (2,160 cells, 6 types) KGA, D2: radius from seen types, column 6 |  | 48.6--95.6 | 48.6--95.6 | **46.7--95.8** | yes |
| 10 | I622 | S61 | Tent (2,160 cells, 6 types) KGA, D3: radius from held-out types, column 2 |  | 0.576 | 0.576 | **0.667** | yes |
| 10 | I622 | S61 | Tent (2,160 cells, 6 types) KGA, D3: radius from held-out types, column 3 |  | 899/6/1255 | 899/6/1255 | **881/6/1273** | yes |
| 10 | I622 | S61 | Tent (2,160 cells, 6 types) KGA, D3: radius from held-out types, column 4 |  | 0 | 0 | 0 | yes |
| 10 | I622 | S61 | Tent (2,160 cells, 6 types) KGA, D3: radius from held-out types, column 5 |  | 88.1 | 88.1 | **87.9** | yes |
| 10 | I622 | S61 | Tent (2,160 cells, 6 types) KGA, D3: radius from held-out types, column 6 |  | 50.3--100.0 | 50.3--100.0 | **50.6--100.0** | yes |
| 11 | I622 | S61 | Tent (2,160 cells, 6 types) KGA, D3b: disjoint types, mean of 20, column 2 |  | 1.414 | 1.414 | **1.407** | yes |
| 11 | I622 | S61 | Tent (2,160 cells, 6 types) KGA, D3b: disjoint types, mean of 20, column 3 |  | 815/41/1304 | 815/41/1304 | **813/35/1312** | yes |
| 11 | I622 | S61 | Tent (2,160 cells, 6 types) KGA, D3b: disjoint types, mean of 20, column 4 |  | 1.8 | 1.8 | **1.2** | yes |
| 11 | I622 | S61 | Tent (2,160 cells, 6 types) KGA, D3b: disjoint types, mean of 20, column 5 |  | 85.0 | 85.0 | 85.0 | yes |
| 11 | I622 | S61 | Tent (2,160 cells, 6 types) KGA, D3b: disjoint types, mean of 20, column 6 |  | 50.3--100.0 | 50.3--100.0 | **50.2--100.0** | yes |
| 12 | I622 | S61 | Tent (2,160 cells, 6 types) \quad range over the 20 divisions, column 2 |  | 0.520--4.062 | 0.520--4.062 | **0.524--3.948** | yes |
| 12 | I622 | S61 | Tent (2,160 cells, 6 types) \quad range over the 20 divisions, column 3 |  | 548--951 / 0--103 / 1143--1565 | 548--951 / 0--103 / 1143--1565 | **560--944 / 0--78 / 1158--1592** | yes |
| 12 | I622 | S61 | Tent (2,160 cells, 6 types) \quad range over the 20 divisions, column 4 |  | 0--9 | 0--9 | **0--4** | yes |
| 12 | I622 | S61 | Tent (2,160 cells, 6 types) \quad range over the 20 divisions, column 5 |  | 77.5--91.9 | 77.5--91.9 | **74.8--91.9** | yes |
| 12 | I622 | S61 | Tent (2,160 cells, 6 types) \quad range over the 20 divisions, column 6 |  | 49.2--100.0 | 49.2--100.0 | **49.4--100.0** | yes |
| 13 | I622 | S61 | Tent (2,160 cells, 6 types) Point rule, type held out, column 2 |  | 0.049 | 0.049 | **0.051** | yes |
| 13 | I622 | S61 | Tent (2,160 cells, 6 types) Point rule, type held out, column 3 |  | 1473/687/0 | 1473/687/0 | **1492/668/0** | yes |
| 13 | I622 | S61 | Tent (2,160 cells, 6 types) Point rule, type held out, column 4 |  | 102 | 102 | **117** | yes |
| 13 | I622 | S61 | Tent (2,160 cells, 6 types) Point rule, type held out, column 7 |  | $-0.527$ [$-1.178$, $-0.023$] | $-0.527$ [$-1.178$, $-0.023$] | **$-0.616$ [$-1.206$, $-0.113$]** | yes |
| 14 | I622 | S61 | Tent (2,160 cells, 6 types) Always adapt, column 2 |  | 0.798 | 0.798 | **0.792** | yes |
| 14 | I622 | S61 | Tent (2,160 cells, 6 types) Always adapt, column 3 |  | 2160/0/0 | 2160/0/0 | 2160/0/0 | yes |
| 14 | I622 | S61 | Tent (2,160 cells, 6 types) Always adapt, column 4 |  | 721 | 721 | **719** | yes |
| 14 | I622 | S61 | Tent (2,160 cells, 6 types) Always adapt, column 7 |  | $+0.221$ [$-0.742$, $+0.945$] | $+0.221$ [$-0.742$, $+0.945$] | **$+0.124$ [$-0.798$, $+0.822$]** | yes |
| 15 | I622 | S61 | Tent (2,160 cells, 6 types) Always freeze, column 2 |  | 12.394 | 12.394 | **12.409** | yes |
| 15 | I622 | S61 | Tent (2,160 cells, 6 types) Always freeze, column 3 |  | 0/2160/0 | 0/2160/0 | 0/2160/0 | yes |
| 15 | I622 | S61 | Tent (2,160 cells, 6 types) Always freeze, column 4 |  | 0 | 0 | 0 | yes |
| 15 | I622 | S61 | Tent (2,160 cells, 6 types) Always freeze, column 7 |  | $+11.818$ [$+6.001$, $+17.424$] | $+11.818$ [$+6.001$, $+17.424$] | **$+11.742$ [$+5.924$, $+17.360$]** | yes |
| 16 | I622 | S61 | Tent (2,160 cells, 6 types) Confidence gate, column 2 |  | 0.795 | 0.795 | **0.791** | yes |
| 16 | I622 | S61 | Tent (2,160 cells, 6 types) Confidence gate, column 3 |  | 1834/326/0 | 1834/326/0 | **1833/327/0** | yes |
| 16 | I622 | S61 | Tent (2,160 cells, 6 types) Confidence gate, column 4 |  | 541 | 541 | **540** | yes |
| 16 | I622 | S61 | Tent (2,160 cells, 6 types) Confidence gate, column 7 |  | $+0.219$ [$-0.730$, $+0.881$] | $+0.219$ [$-0.730$, $+0.881$] | **$+0.124$ [$-0.758$, $+0.781$]** | yes |
| 17 | I622 | S61 | Tent (2,160 cells, 6 types) Entropy gate, column 2 |  | 0.812 | 0.812 | **0.806** | yes |
| 17 | I622 | S61 | Tent (2,160 cells, 6 types) Entropy gate, column 3 |  | 1812/348/0 | 1812/348/0 | 1812/348/0 | yes |
| 17 | I622 | S61 | Tent (2,160 cells, 6 types) Entropy gate, column 4 |  | 537 | 537 | **536** | yes |
| 17 | I622 | S61 | Tent (2,160 cells, 6 types) Entropy gate, column 7 |  | $+0.235$ [$-0.712$, $+0.885$] | $+0.235$ [$-0.712$, $+0.885$] | **$+0.138$ [$-0.738$, $+0.787$]** | yes |
| 18 | I622 | S61 | Tent (2,160 cells, 6 types) Drift gate, column 2 |  | 12.394 | 12.394 | **12.409** | yes |
| 18 | I622 | S61 | Tent (2,160 cells, 6 types) Drift gate, column 3 |  | 0/2160/0 | 0/2160/0 | 0/2160/0 | yes |
| 18 | I622 | S61 | Tent (2,160 cells, 6 types) Drift gate, column 4 |  | 0 | 0 | 0 | yes |
| 18 | I622 | S61 | Tent (2,160 cells, 6 types) Drift gate, column 7 |  | $+11.818$ [$+6.001$, $+17.424$] | $+11.818$ [$+6.001$, $+17.424$] | **$+11.742$ [$+5.924$, $+17.360$]** | yes |
| 19 | I622 | S61 | Tent (2,160 cells, 6 types) ATC-style gate, column 2 |  | 0.350 | 0.350 | **0.385** | yes |
| 19 | I622 | S61 | Tent (2,160 cells, 6 types) ATC-style gate, column 3 |  | 1467/693/0 | 1467/693/0 | **1445/715/0** | yes |
| 19 | I622 | S61 | Tent (2,160 cells, 6 types) ATC-style gate, column 4 |  | 240 | 240 | **238** | yes |
| 19 | I622 | S61 | Tent (2,160 cells, 6 types) ATC-style gate, column 7 |  | $-0.226$ [$-0.919$, $+0.199$] | $-0.226$ [$-0.919$, $+0.199$] | **$-0.282$ [$-0.934$, $+0.170$]** | yes |
| 20 | I622 | S61 | Tent (2,160 cells, 6 types) Tuned threshold, confidence drop, column 2 |  | 1.024 | 1.024 | **0.993** | yes |
| 20 | I622 | S61 | Tent (2,160 cells, 6 types) Tuned threshold, confidence drop, column 3 |  | 1583/577/0 | 1583/577/0 | **1517/643/0** | yes |
| 20 | I622 | S61 | Tent (2,160 cells, 6 types) Tuned threshold, confidence drop, column 4 |  | 509 | 509 | **445** | yes |
| 20 | I622 | S61 | Tent (2,160 cells, 6 types) Tuned threshold, confidence drop, column 7 |  | $+0.448$ [$-0.048$, $+0.808$] | $+0.448$ [$-0.048$, $+0.808$] | **$+0.326$ [$-0.165$, $+0.652$]** | yes |
| 21 | I622 | S61 | Tent (2,160 cells, 6 types) Tuned threshold, entropy drop, column 2 |  | 1.118 | 1.118 | **1.111** | yes |
| 21 | I622 | S61 | Tent (2,160 cells, 6 types) Tuned threshold, entropy drop, column 3 |  | 1769/391/0 | 1769/391/0 | **1768/392/0** | yes |
| 21 | I622 | S61 | Tent (2,160 cells, 6 types) Tuned threshold, entropy drop, column 4 |  | 612 | 612 | **609** | yes |
| 21 | I622 | S61 | Tent (2,160 cells, 6 types) Tuned threshold, entropy drop, column 7 |  | $+0.542$ [0.000, $+0.920$] | $+0.542$ [0.000, $+0.920$] | **$+0.444$ [$-0.078$, $+0.817$]** | yes |
| 22 | I622 | S61 | Tent (2,160 cells, 6 types) Tuned threshold, marginal KL, column 2 |  | 0.795 | 0.795 | **0.794** | yes |
| 22 | I622 | S61 | Tent (2,160 cells, 6 types) Tuned threshold, marginal KL, column 3 |  | 1123/1037/0 | 1123/1037/0 | **1122/1038/0** | yes |
| 22 | I622 | S61 | Tent (2,160 cells, 6 types) Tuned threshold, marginal KL, column 4 |  | 156 | 156 | 156 | yes |
| 22 | I622 | S61 | Tent (2,160 cells, 6 types) Tuned threshold, marginal KL, column 7 |  | $+0.219$ [$+0.111$, $+0.323$] | $+0.219$ [$+0.111$, $+0.323$] | **$+0.126$ [$-0.079$, $+0.293$]** | yes |
| 23 | I622 | S61 | Tent (2,160 cells, 6 types) Tuned threshold, balance drop, column 2 |  | 0.052 | 0.052 | **0.055** | yes |
| 23 | I622 | S61 | Tent (2,160 cells, 6 types) Tuned threshold, balance drop, column 3 |  | 1427/733/0 | 1427/733/0 | **1419/741/0** | yes |
| 23 | I622 | S61 | Tent (2,160 cells, 6 types) Tuned threshold, balance drop, column 4 |  | 77 | 77 | **78** | yes |
| 23 | I622 | S61 | Tent (2,160 cells, 6 types) Tuned threshold, balance drop, column 7 |  | $-0.524$ [$-1.176$, $-0.024$] | $-0.524$ [$-1.176$, $-0.024$] | **$-0.612$ [$-1.198$, $-0.109$]** | yes |
| 26 | I622 | S61 | EATA (2,160 cells, 6 types) KGA, D1: random cells, column 2 |  | 0.160 | 0.160 | **0.171** | yes |
| 26 | I622 | S61 | EATA (2,160 cells, 6 types) KGA, D1: random cells, column 3 |  | 1207/118/835 | 1207/118/835 | **1199/107/854** | yes |
| 26 | I622 | S61 | EATA (2,160 cells, 6 types) KGA, D1: random cells, column 4 |  | 0 | 0 | 0 | yes |
| 26 | I622 | S61 | EATA (2,160 cells, 6 types) KGA, D1: random cells, column 5 |  | 90.6 | 90.6 | **91.1** | yes |
| 26 | I622 | S61 | EATA (2,160 cells, 6 types) KGA, D1: random cells, column 6 |  | 84.2--98.1 | 84.2--98.1 | **83.3--98.3** | yes |
| 27 | I622 | S61 | EATA (2,160 cells, 6 types) KGA, D2: radius from seen types, column 2 |  | 0.171 | 0.171 | 0.171 | yes |
| 27 | I622 | S61 | EATA (2,160 cells, 6 types) KGA, D2: radius from seen types, column 3 |  | 1206/110/844 | 1206/110/844 | **1207/111/842** | yes |
| 27 | I622 | S61 | EATA (2,160 cells, 6 types) KGA, D2: radius from seen types, column 4 |  | 1 | 1 | 1 | yes |
| 27 | I622 | S61 | EATA (2,160 cells, 6 types) KGA, D2: radius from seen types, column 5 |  | 59.3 | 59.3 | **61.1** | yes |
| 27 | I622 | S61 | EATA (2,160 cells, 6 types) KGA, D2: radius from seen types, column 6 |  | 30.6--88.1 | 30.6--88.1 | **38.3--88.9** | yes |
| 28 | I622 | S61 | EATA (2,160 cells, 6 types) KGA, D3: radius from held-out types, column 2 |  | 0.854 | 0.854 | **0.793** | yes |
| 28 | I622 | S61 | EATA (2,160 cells, 6 types) KGA, D3: radius from held-out types, column 3 |  | 883/0/1277 | 883/0/1277 | **893/0/1267** | yes |
| 28 | I622 | S61 | EATA (2,160 cells, 6 types) KGA, D3: radius from held-out types, column 4 |  | 0 | 0 | 0 | yes |
| 28 | I622 | S61 | EATA (2,160 cells, 6 types) KGA, D3: radius from held-out types, column 5 |  | 88.1 | 88.1 | 88.1 | yes |
| 28 | I622 | S61 | EATA (2,160 cells, 6 types) KGA, D3: radius from held-out types, column 6 |  | 50.3--100.0 | 50.3--100.0 | 50.3--100.0 | yes |
| 29 | I622 | S61 | EATA (2,160 cells, 6 types) KGA, D3b: disjoint types, mean of 20, column 2 |  | 1.523 | 1.523 | **1.470** | yes |
| 29 | I622 | S61 | EATA (2,160 cells, 6 types) KGA, D3b: disjoint types, mean of 20, column 3 |  | 845/6/1309 | 845/6/1309 | **858/6/1296** | yes |
| 29 | I622 | S61 | EATA (2,160 cells, 6 types) KGA, D3b: disjoint types, mean of 20, column 4 |  | 0.2 | 0.2 | **0.9** | yes |
| 29 | I622 | S61 | EATA (2,160 cells, 6 types) KGA, D3b: disjoint types, mean of 20, column 5 |  | 85.0 | 85.0 | 85.0 | yes |
| 29 | I622 | S61 | EATA (2,160 cells, 6 types) KGA, D3b: disjoint types, mean of 20, column 6 |  | 49.4--100.0 | 49.4--100.0 | **49.3--100.0** | yes |
| 30 | I622 | S61 | EATA (2,160 cells, 6 types) \quad range over the 20 divisions, column 2 |  | 0.655--4.200 | 0.655--4.200 | **0.664--4.351** | yes |
| 30 | I622 | S61 | EATA (2,160 cells, 6 types) \quad range over the 20 divisions, column 3 |  | 599--966 / 0--25 / 1192--1540 | 599--966 / 0--25 / 1192--1540 | **628--984 / 0--22 / 1175--1512** | yes |
| 30 | I622 | S61 | EATA (2,160 cells, 6 types) \quad range over the 20 divisions, column 4 |  | 0--2 | 0--2 | **0--4** | yes |
| 30 | I622 | S61 | EATA (2,160 cells, 6 types) \quad range over the 20 divisions, column 5 |  | 70.2--91.8 | 70.2--91.8 | **72.2--91.8** | yes |
| 30 | I622 | S61 | EATA (2,160 cells, 6 types) \quad range over the 20 divisions, column 6 |  | 35.8--100.0 | 35.8--100.0 | **35.3--100.0** | yes |
| 31 | I622 | S61 | EATA (2,160 cells, 6 types) Point rule, type held out, column 2 |  | 0.025 | 0.025 | **0.028** | yes |
| 31 | I622 | S61 | EATA (2,160 cells, 6 types) Point rule, type held out, column 3 |  | 1584/576/0 | 1584/576/0 | 1584/576/0 | yes |
| 31 | I622 | S61 | EATA (2,160 cells, 6 types) Point rule, type held out, column 4 |  | 64 | 64 | **69** | yes |
| 31 | I622 | S61 | EATA (2,160 cells, 6 types) Point rule, type held out, column 7 |  | $-0.829$ [$-1.632$, $-0.144$] | $-0.829$ [$-1.632$, $-0.144$] | **$-0.765$ [$-1.571$, $-0.081$]** | yes |
| 32 | I622 | S61 | EATA (2,160 cells, 6 types) Always adapt, column 2 |  | 0.328 | 0.328 | **0.326** | yes |
| 32 | I622 | S61 | EATA (2,160 cells, 6 types) Always adapt, column 3 |  | 2160/0/0 | 2160/0/0 | 2160/0/0 | yes |
| 32 | I622 | S61 | EATA (2,160 cells, 6 types) Always adapt, column 4 |  | 559 | 559 | **556** | yes |
| 32 | I622 | S61 | EATA (2,160 cells, 6 types) Always adapt, column 7 |  | $-0.526$ [$-1.447$, $+0.284$] | $-0.526$ [$-1.447$, $+0.284$] | **$-0.467$ [$-1.429$, $+0.348$]** | yes |
| 33 | I622 | S61 | EATA (2,160 cells, 6 types) Always freeze, column 2 |  | 13.134 | 13.134 | **13.138** | yes |
| 33 | I622 | S61 | EATA (2,160 cells, 6 types) Always freeze, column 3 |  | 0/2160/0 | 0/2160/0 | 0/2160/0 | yes |
| 33 | I622 | S61 | EATA (2,160 cells, 6 types) Always freeze, column 4 |  | 0 | 0 | 0 | yes |
| 33 | I622 | S61 | EATA (2,160 cells, 6 types) Always freeze, column 7 |  | $+12.280$ [$+6.177$, $+18.161$] | $+12.280$ [$+6.177$, $+18.161$] | **$+12.345$ [$+6.242$, $+18.179$]** | yes |
| 34 | I622 | S61 | EATA (2,160 cells, 6 types) Confidence gate, column 2 |  | 0.270 | 0.270 | **0.268** | yes |
| 34 | I622 | S61 | EATA (2,160 cells, 6 types) Confidence gate, column 3 |  | 1613/547/0 | 1613/547/0 | 1613/547/0 | yes |
| 34 | I622 | S61 | EATA (2,160 cells, 6 types) Confidence gate, column 4 |  | 243 | 243 | **244** | yes |
| 34 | I622 | S61 | EATA (2,160 cells, 6 types) Confidence gate, column 7 |  | $-0.584$ [$-1.465$, $+0.126$] | $-0.584$ [$-1.465$, $+0.126$] | **$-0.525$ [$-1.417$, $+0.186$]** | yes |
| 35 | I622 | S61 | EATA (2,160 cells, 6 types) Entropy gate, column 2 |  | 0.301 | 0.301 | 0.301 | yes |
| 35 | I622 | S61 | EATA (2,160 cells, 6 types) Entropy gate, column 3 |  | 1587/573/0 | 1587/573/0 | **1588/572/0** | yes |
| 35 | I622 | S61 | EATA (2,160 cells, 6 types) Entropy gate, column 4 |  | 240 | 240 | **242** | yes |
| 35 | I622 | S61 | EATA (2,160 cells, 6 types) Entropy gate, column 7 |  | $-0.553$ [$-1.408$, $+0.139$] | $-0.553$ [$-1.408$, $+0.139$] | **$-0.492$ [$-1.365$, $+0.199$]** | yes |
| 36 | I622 | S61 | EATA (2,160 cells, 6 types) Drift gate, column 2 |  | 13.134 | 13.134 | **13.138** | yes |
| 36 | I622 | S61 | EATA (2,160 cells, 6 types) Drift gate, column 3 |  | 0/2160/0 | 0/2160/0 | 0/2160/0 | yes |
| 36 | I622 | S61 | EATA (2,160 cells, 6 types) Drift gate, column 4 |  | 0 | 0 | 0 | yes |
| 36 | I622 | S61 | EATA (2,160 cells, 6 types) Drift gate, column 7 |  | $+12.280$ [$+6.177$, $+18.161$] | $+12.280$ [$+6.177$, $+18.161$] | **$+12.345$ [$+6.242$, $+18.179$]** | yes |
| 37 | I622 | S61 | EATA (2,160 cells, 6 types) ATC-style gate, column 2 |  | 0.198 | 0.198 | **0.207** | yes |
| 37 | I622 | S61 | EATA (2,160 cells, 6 types) ATC-style gate, column 3 |  | 1443/717/0 | 1443/717/0 | **1447/713/0** | yes |
| 37 | I622 | S61 | EATA (2,160 cells, 6 types) ATC-style gate, column 4 |  | 113 | 113 | **121** | yes |
| 37 | I622 | S61 | EATA (2,160 cells, 6 types) ATC-style gate, column 7 |  | $-0.656$ [$-1.423$, $-0.012$] | $-0.656$ [$-1.423$, $-0.012$] | **$-0.586$ [$-1.398$, $+0.054$]** | yes |
| 38 | I622 | S61 | EATA (2,160 cells, 6 types) Tuned threshold, confidence drop, column 2 |  | 0.434 | 0.434 | **0.437** | yes |
| 38 | I622 | S61 | EATA (2,160 cells, 6 types) Tuned threshold, confidence drop, column 3 |  | 1649/511/0 | 1649/511/0 | **1656/504/0** | yes |
| 38 | I622 | S61 | EATA (2,160 cells, 6 types) Tuned threshold, confidence drop, column 4 |  | 338 | 338 | **343** | yes |
| 38 | I622 | S61 | EATA (2,160 cells, 6 types) Tuned threshold, confidence drop, column 7 |  | $-0.420$ [$-1.132$, $+0.206$] | $-0.420$ [$-1.132$, $+0.206$] | **$-0.356$ [$-1.098$, $+0.269$]** | yes |
| 39 | I622 | S61 | EATA (2,160 cells, 6 types) Tuned threshold, entropy drop, column 2 |  | 0.399 | 0.399 | **0.391** | yes |
| 39 | I622 | S61 | EATA (2,160 cells, 6 types) Tuned threshold, entropy drop, column 3 |  | 1759/401/0 | 1759/401/0 | **1774/386/0** | yes |
| 39 | I622 | S61 | EATA (2,160 cells, 6 types) Tuned threshold, entropy drop, column 4 |  | 387 | 387 | **395** | yes |
| 39 | I622 | S61 | EATA (2,160 cells, 6 types) Tuned threshold, entropy drop, column 7 |  | $-0.455$ [$-1.254$, $+0.243$] | $-0.455$ [$-1.254$, $+0.243$] | **$-0.402$ [$-1.253$, $+0.300$]** | yes |
| 40 | I622 | S61 | EATA (2,160 cells, 6 types) Tuned threshold, marginal KL, column 2 |  | 0.264 | 0.264 | **0.274** | yes |
| 40 | I622 | S61 | EATA (2,160 cells, 6 types) Tuned threshold, marginal KL, column 3 |  | 1292/868/0 | 1292/868/0 | **1275/885/0** | yes |
| 40 | I622 | S61 | EATA (2,160 cells, 6 types) Tuned threshold, marginal KL, column 4 |  | 65 | 65 | **61** | yes |
| 40 | I622 | S61 | EATA (2,160 cells, 6 types) Tuned threshold, marginal KL, column 7 |  | $-0.590$ [$-1.355$, $+0.018$] | $-0.590$ [$-1.355$, $+0.018$] | **$-0.519$ [$-1.330$, $+0.075$]** | yes |
| 41 | I622 | S61 | EATA (2,160 cells, 6 types) Tuned threshold, balance drop, column 2 |  | 0.029 | 0.029 | **0.026** | yes |
| 41 | I622 | S61 | EATA (2,160 cells, 6 types) Tuned threshold, balance drop, column 3 |  | 1581/579/0 | 1581/579/0 | **1585/575/0** | yes |
| 41 | I622 | S61 | EATA (2,160 cells, 6 types) Tuned threshold, balance drop, column 4 |  | 70 | 70 | **68** | yes |
| 41 | I622 | S61 | EATA (2,160 cells, 6 types) Tuned threshold, balance drop, column 7 |  | $-0.825$ [$-1.632$, $-0.139$] | $-0.825$ [$-1.632$, $-0.139$] | **$-0.767$ [$-1.573$, $-0.080$]** | yes |
| 44 | I622 | S61 | SAR (2,160 cells, 6 types) KGA, D1: random cells, column 2 |  | 0.166 | 0.166 | **0.164** | yes |
| 44 | I622 | S61 | SAR (2,160 cells, 6 types) KGA, D1: random cells, column 3 |  | 1430/0/730 | 1430/0/730 | **1432/0/728** | yes |
| 44 | I622 | S61 | SAR (2,160 cells, 6 types) KGA, D1: random cells, column 4 |  | 1 | 1 | 1 | yes |
| 44 | I622 | S61 | SAR (2,160 cells, 6 types) KGA, D1: random cells, column 5 |  | 89.5 | 89.5 | **89.9** | yes |
| 44 | I622 | S61 | SAR (2,160 cells, 6 types) KGA, D1: random cells, column 6 |  | 80.3--97.2 | 80.3--97.2 | **80.8--96.4** | yes |
| 45 | I622 | S61 | SAR (2,160 cells, 6 types) KGA, D2: radius from seen types, column 2 |  | 0.160 | 0.160 | **0.162** | yes |
| 45 | I622 | S61 | SAR (2,160 cells, 6 types) KGA, D2: radius from seen types, column 3 |  | 1436/0/724 | 1436/0/724 | 1436/0/724 | yes |
| 45 | I622 | S61 | SAR (2,160 cells, 6 types) KGA, D2: radius from seen types, column 4 |  | 0 | 0 | 0 | yes |
| 45 | I622 | S61 | SAR (2,160 cells, 6 types) KGA, D2: radius from seen types, column 5 |  | 50.8 | 50.8 | **50.2** | yes |
| 45 | I622 | S61 | SAR (2,160 cells, 6 types) KGA, D2: radius from seen types, column 6 |  | 26.1--76.1 | 26.1--76.1 | **30.0--72.8** | yes |
| 46 | I622 | S61 | SAR (2,160 cells, 6 types) KGA, D3: radius from held-out types, column 2 |  | 1.345 | 1.345 | **1.219** | yes |
| 46 | I622 | S61 | SAR (2,160 cells, 6 types) KGA, D3: radius from held-out types, column 3 |  | 867/0/1293 | 867/0/1293 | **885/0/1275** | yes |
| 46 | I622 | S61 | SAR (2,160 cells, 6 types) KGA, D3: radius from held-out types, column 4 |  | 0 | 0 | 0 | yes |
| 46 | I622 | S61 | SAR (2,160 cells, 6 types) KGA, D3: radius from held-out types, column 5 |  | 91.7 | 91.7 | 91.7 | yes |
| 46 | I622 | S61 | SAR (2,160 cells, 6 types) KGA, D3: radius from held-out types, column 6 |  | 50.0--100.0 | 50.0--100.0 | 50.0--100.0 | yes |
| 47 | I622 | S61 | SAR (2,160 cells, 6 types) KGA, D3b: disjoint types, mean of 20, column 2 |  | 2.106 | 2.106 | **2.153** | yes |
| 47 | I622 | S61 | SAR (2,160 cells, 6 types) KGA, D3b: disjoint types, mean of 20, column 3 |  | 861/0/1299 | 861/0/1299 | 861/0/1299 | yes |
| 47 | I622 | S61 | SAR (2,160 cells, 6 types) KGA, D3b: disjoint types, mean of 20, column 4 |  | 0.0 | 0.0 | 0.0 | yes |
| 47 | I622 | S61 | SAR (2,160 cells, 6 types) KGA, D3b: disjoint types, mean of 20, column 5 |  | 84.3 | 84.3 | **84.1** | yes |
| 47 | I622 | S61 | SAR (2,160 cells, 6 types) KGA, D3b: disjoint types, mean of 20, column 6 |  | 48.5--100.0 | 48.5--100.0 | **48.2--100.0** | yes |
| 48 | I622 | S61 | SAR (2,160 cells, 6 types) \quad range over the 20 divisions, column 2 |  | 0.950--5.963 | 0.950--5.963 | **0.891--5.941** | yes |
| 48 | I622 | S61 | SAR (2,160 cells, 6 types) \quad range over the 20 divisions, column 3 |  | 549--1057 / 0 / 1103--1611 | 549--1057 / 0 / 1103--1611 | **549--1061 / 0 / 1099--1611** | yes |
| 48 | I622 | S61 | SAR (2,160 cells, 6 types) \quad range over the 20 divisions, column 4 |  | 0 | 0 | 0 | yes |
| 48 | I622 | S61 | SAR (2,160 cells, 6 types) \quad range over the 20 divisions, column 5 |  | 71.5--91.7 | 71.5--91.7 | **68.9--91.7** | yes |
| 48 | I622 | S61 | SAR (2,160 cells, 6 types) \quad range over the 20 divisions, column 6 |  | 20.6--100.0 | 20.6--100.0 | **13.9--100.0** | yes |
| 49 | I622 | S61 | SAR (2,160 cells, 6 types) Point rule, type held out, column 2 |  | 0.031 | 0.031 | **0.033** | yes |
| 49 | I622 | S61 | SAR (2,160 cells, 6 types) Point rule, type held out, column 3 |  | 2002/158/0 | 2002/158/0 | **2013/147/0** | yes |
| 49 | I622 | S61 | SAR (2,160 cells, 6 types) Point rule, type held out, column 4 |  | 137 | 137 | **147** | yes |
| 49 | I622 | S61 | SAR (2,160 cells, 6 types) Point rule, type held out, column 7 |  | $-1.314$ [$-2.216$, $-0.447$] | $-1.314$ [$-2.216$, $-0.447$] | **$-1.187$ [$-2.092$, $-0.324$]** | yes |
| 50 | I622 | S61 | SAR (2,160 cells, 6 types) Always adapt, column 2 |  | 0.034 | 0.034 | 0.034 | yes |
| 50 | I622 | S61 | SAR (2,160 cells, 6 types) Always adapt, column 3 |  | 2160/0/0 | 2160/0/0 | 2160/0/0 | yes |
| 50 | I622 | S61 | SAR (2,160 cells, 6 types) Always adapt, column 4 |  | 224 | 224 | 224 | yes |
| 50 | I622 | S61 | SAR (2,160 cells, 6 types) Always adapt, column 7 |  | $-1.312$ [$-2.215$, $-0.443$] | $-1.312$ [$-2.215$, $-0.443$] | **$-1.186$ [$-2.092$, $-0.323$]** | yes |
| 51 | I622 | S61 | SAR (2,160 cells, 6 types) Always freeze, column 2 |  | 14.047 | 14.047 | 14.047 | yes |
| 51 | I622 | S61 | SAR (2,160 cells, 6 types) Always freeze, column 3 |  | 0/2160/0 | 0/2160/0 | 0/2160/0 | yes |
| 51 | I622 | S61 | SAR (2,160 cells, 6 types) Always freeze, column 4 |  | 0 | 0 | 0 | yes |
| 51 | I622 | S61 | SAR (2,160 cells, 6 types) Always freeze, column 7 |  | $+12.702$ [$+6.370$, $+18.848$] | $+12.702$ [$+6.370$, $+18.848$] | **$+12.828$ [$+6.496$, $+18.865$]** | yes |
| 52 | I622 | S61 | SAR (2,160 cells, 6 types) Confidence gate, column 2 |  | 0.382 | 0.382 | 0.382 | yes |
| 52 | I622 | S61 | SAR (2,160 cells, 6 types) Confidence gate, column 3 |  | 1224/936/0 | 1224/936/0 | 1224/936/0 | yes |
| 52 | I622 | S61 | SAR (2,160 cells, 6 types) Confidence gate, column 4 |  | 0 | 0 | 0 | yes |
| 52 | I622 | S61 | SAR (2,160 cells, 6 types) Confidence gate, column 7 |  | $-0.963$ [$-1.783$, $-0.242$] | $-0.963$ [$-1.783$, $-0.242$] | **$-0.837$ [$-1.691$, $-0.116$]** | yes |
| 53 | I622 | S61 | SAR (2,160 cells, 6 types) Entropy gate, column 2 |  | 0.571 | 0.571 | 0.571 | yes |
| 53 | I622 | S61 | SAR (2,160 cells, 6 types) Entropy gate, column 3 |  | 1139/1021/0 | 1139/1021/0 | 1139/1021/0 | yes |
| 53 | I622 | S61 | SAR (2,160 cells, 6 types) Entropy gate, column 4 |  | 0 | 0 | 0 | yes |
| 53 | I622 | S61 | SAR (2,160 cells, 6 types) Entropy gate, column 7 |  | $-0.774$ [$-1.380$, $-0.242$] | $-0.774$ [$-1.380$, $-0.242$] | **$-0.648$ [$-1.254$, $-0.116$]** | yes |
| 54 | I622 | S61 | SAR (2,160 cells, 6 types) Drift gate, column 2 |  | 10.559 | 10.559 | 10.559 | yes |
| 54 | I622 | S61 | SAR (2,160 cells, 6 types) Drift gate, column 3 |  | 900/1260/0 | 900/1260/0 | 900/1260/0 | yes |
| 54 | I622 | S61 | SAR (2,160 cells, 6 types) Drift gate, column 4 |  | 221 | 221 | 221 | yes |
| 54 | I622 | S61 | SAR (2,160 cells, 6 types) Drift gate, column 7 |  | $+9.214$ [$+2.066$, $+17.582$] | $+9.214$ [$+2.066$, $+17.582$] | **$+9.340$ [$+2.324$, $+17.612$]** | yes |
| 55 | I622 | S61 | SAR (2,160 cells, 6 types) ATC-style gate, column 2 |  | 0.881 | 0.881 | **0.869** | yes |
| 55 | I622 | S61 | SAR (2,160 cells, 6 types) ATC-style gate, column 3 |  | 1081/1079/0 | 1081/1079/0 | **1088/1072/0** | yes |
| 55 | I622 | S61 | SAR (2,160 cells, 6 types) ATC-style gate, column 4 |  | 0 | 0 | 0 | yes |
| 55 | I622 | S61 | SAR (2,160 cells, 6 types) ATC-style gate, column 7 |  | $-0.464$ [$-0.836$, $-0.134$] | $-0.464$ [$-0.836$, $-0.134$] | **$-0.350$ [$-0.584$, $-0.116$]** | yes |
| 56 | I622 | S61 | SAR (2,160 cells, 6 types) Tuned threshold, confidence drop, column 2 |  | 0.036 | 0.036 | 0.036 | yes |
| 56 | I622 | S61 | SAR (2,160 cells, 6 types) Tuned threshold, confidence drop, column 3 |  | 2155/5/0 | 2155/5/0 | 2155/5/0 | yes |
| 56 | I622 | S61 | SAR (2,160 cells, 6 types) Tuned threshold, confidence drop, column 4 |  | 224 | 224 | 224 | yes |
| 56 | I622 | S61 | SAR (2,160 cells, 6 types) Tuned threshold, confidence drop, column 7 |  | $-1.309$ [$-2.215$, $-0.440$] | $-1.309$ [$-2.215$, $-0.440$] | **$-1.184$ [$-2.090$, $-0.321$]** | yes |
| 57 | I622 | S61 | SAR (2,160 cells, 6 types) Tuned threshold, entropy drop, column 2 |  | 0.035 | 0.035 | 0.035 | yes |
| 57 | I622 | S61 | SAR (2,160 cells, 6 types) Tuned threshold, entropy drop, column 3 |  | 2060/100/0 | 2060/100/0 | 2060/100/0 | yes |
| 57 | I622 | S61 | SAR (2,160 cells, 6 types) Tuned threshold, entropy drop, column 4 |  | 178 | 178 | 178 | yes |
| 57 | I622 | S61 | SAR (2,160 cells, 6 types) Tuned threshold, entropy drop, column 7 |  | $-1.310$ [$-2.215$, $-0.440$] | $-1.310$ [$-2.215$, $-0.440$] | **$-1.185$ [$-2.092$, $-0.322$]** | yes |
| 58 | I622 | S61 | SAR (2,160 cells, 6 types) Tuned threshold, marginal KL, column 2 |  | 0.035 | 0.035 | 0.035 | yes |
| 58 | I622 | S61 | SAR (2,160 cells, 6 types) Tuned threshold, marginal KL, column 3 |  | 1847/313/0 | 1847/313/0 | **1867/293/0** | yes |
| 58 | I622 | S61 | SAR (2,160 cells, 6 types) Tuned threshold, marginal KL, column 4 |  | 67 | 67 | **77** | yes |
| 58 | I622 | S61 | SAR (2,160 cells, 6 types) Tuned threshold, marginal KL, column 7 |  | $-1.310$ [$-2.215$, $-0.440$] | $-1.310$ [$-2.215$, $-0.440$] | **$-1.184$ [$-2.092$, $-0.321$]** | yes |
| 59 | I622 | S61 | SAR (2,160 cells, 6 types) Tuned threshold, balance drop, column 2 |  | 0.026 | 0.026 | 0.026 | yes |
| 59 | I622 | S61 | SAR (2,160 cells, 6 types) Tuned threshold, balance drop, column 3 |  | 1948/212/0 | 1948/212/0 | **1949/211/0** | yes |
| 59 | I622 | S61 | SAR (2,160 cells, 6 types) Tuned threshold, balance drop, column 4 |  | 106 | 106 | 106 | yes |
| 59 | I622 | S61 | SAR (2,160 cells, 6 types) Tuned threshold, balance drop, column 7 |  | $-1.319$ [$-2.219$, $-0.453$] | $-1.319$ [$-2.219$, $-0.453$] | **$-1.193$ [$-2.094$, $-0.331$]** | yes |

### supp/tab_n15.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 8 | I623 | S62 | Tent (1,350 cells, 15 types) KGA, D1: random cells, column 2 |  | 0.177 | 0.177 | **0.191** | yes |
| 8 | I623 | S62 | Tent (1,350 cells, 15 types) KGA, D1: random cells, column 3 |  | 691/241/418 | 691/241/418 | **699/204/447** | yes |
| 8 | I623 | S62 | Tent (1,350 cells, 15 types) KGA, D1: random cells, column 4 |  | 0 | 0 | **1** | yes |
| 8 | I623 | S62 | Tent (1,350 cells, 15 types) KGA, D1: random cells, column 5 |  | 90.6 | 90.6 | **90.5** | yes |
| 8 | I623 | S62 | Tent (1,350 cells, 15 types) KGA, D1: random cells, column 6 |  | 72.2--98.9 | 72.2--98.9 | **74.4--97.8** | yes |
| 9 | I623 | S62 | Tent (1,350 cells, 15 types) KGA, D2: radius from seen types, column 2 |  | 0.206 | 0.206 | **0.218** | yes |
| 9 | I623 | S62 | Tent (1,350 cells, 15 types) KGA, D2: radius from seen types, column 3 |  | 676/196/478 | 676/196/478 | **693/184/473** | yes |
| 9 | I623 | S62 | Tent (1,350 cells, 15 types) KGA, D2: radius from seen types, column 4 |  | 0 | 0 | 0 | yes |
| 9 | I623 | S62 | Tent (1,350 cells, 15 types) KGA, D2: radius from seen types, column 5 |  | 83.2 | 83.2 | **82.7** | yes |
| 9 | I623 | S62 | Tent (1,350 cells, 15 types) KGA, D2: radius from seen types, column 6 |  | 36.7--97.8 | 36.7--97.8 | **33.3--98.9** | yes |
| 10 | I623 | S62 | Tent (1,350 cells, 15 types) KGA, D3: radius from held-out types, column 2 |  | 0.249 | 0.249 | **0.279** | yes |
| 10 | I623 | S62 | Tent (1,350 cells, 15 types) KGA, D3: radius from held-out types, column 3 |  | 659/123/568 | 659/123/568 | **665/96/589** | yes |
| 10 | I623 | S62 | Tent (1,350 cells, 15 types) KGA, D3: radius from held-out types, column 4 |  | 0 | 0 | 0 | yes |
| 10 | I623 | S62 | Tent (1,350 cells, 15 types) KGA, D3: radius from held-out types, column 5 |  | 89.9 | 89.9 | **90.0** | yes |
| 10 | I623 | S62 | Tent (1,350 cells, 15 types) KGA, D3: radius from held-out types, column 6 |  | 35.6--100.0 | 35.6--100.0 | **41.1--100.0** | yes |
| 11 | I623 | S62 | Tent (1,350 cells, 15 types) KGA, D3b: disjoint types, mean of 20, column 2 |  | 0.339 | 0.339 | **0.350** | yes |
| 11 | I623 | S62 | Tent (1,350 cells, 15 types) KGA, D3b: disjoint types, mean of 20, column 3 |  | 638/89/622 | 638/89/622 | **651/68/632** | yes |
| 11 | I623 | S62 | Tent (1,350 cells, 15 types) KGA, D3b: disjoint types, mean of 20, column 4 |  | 0.3 | 0.3 | **0.6** | yes |
| 11 | I623 | S62 | Tent (1,350 cells, 15 types) KGA, D3b: disjoint types, mean of 20, column 5 |  | 89.4 | 89.4 | **89.5** | yes |
| 11 | I623 | S62 | Tent (1,350 cells, 15 types) KGA, D3b: disjoint types, mean of 20, column 6 |  | 47.3--100.0 | 47.3--100.0 | **47.4--100.0** | yes |
| 12 | I623 | S62 | Tent (1,350 cells, 15 types) \quad range over the 20 divisions, column 2 |  | 0.231--0.560 | 0.231--0.560 | **0.248--0.499** | yes |
| 12 | I623 | S62 | Tent (1,350 cells, 15 types) \quad range over the 20 divisions, column 3 |  | 587--662 / 32--141 / 561--722 | 587--662 / 32--141 / 561--722 | **610--676 / 30--109 / 579--708** | yes |
| 12 | I623 | S62 | Tent (1,350 cells, 15 types) \quad range over the 20 divisions, column 4 |  | 0--4 | 0--4 | 0--4 | yes |
| 12 | I623 | S62 | Tent (1,350 cells, 15 types) \quad range over the 20 divisions, column 5 |  | 86.8--96.0 | 86.8--96.0 | **86.9--96.1** | yes |
| 12 | I623 | S62 | Tent (1,350 cells, 15 types) \quad range over the 20 divisions, column 6 |  | 23.3--100.0 | 23.3--100.0 | **21.1--100.0** | yes |
| 13 | I623 | S62 | Tent (1,350 cells, 15 types) Point rule, type held out, column 2 |  | 0.065 | 0.065 | **0.064** | yes |
| 13 | I623 | S62 | Tent (1,350 cells, 15 types) Point rule, type held out, column 3 |  | 838/512/0 | 838/512/0 | **867/483/0** | yes |
| 13 | I623 | S62 | Tent (1,350 cells, 15 types) Point rule, type held out, column 4 |  | 42 | 42 | **52** | yes |
| 13 | I623 | S62 | Tent (1,350 cells, 15 types) Point rule, type held out, column 7 |  | $-0.184$ [$-0.327$, $-0.056$] | $-0.184$ [$-0.327$, $-0.056$] | **$-0.215$ [$-0.385$, $-0.058$]** | yes |
| 14 | I623 | S62 | Tent (1,350 cells, 15 types) Always adapt, column 2 |  | 1.135 | 1.135 | **1.023** | yes |
| 14 | I623 | S62 | Tent (1,350 cells, 15 types) Always adapt, column 3 |  | 1350/0/0 | 1350/0/0 | 1350/0/0 | yes |
| 14 | I623 | S62 | Tent (1,350 cells, 15 types) Always adapt, column 4 |  | 505 | 505 | **497** | yes |
| 14 | I623 | S62 | Tent (1,350 cells, 15 types) Always adapt, column 7 |  | $+0.886$ [$+0.398$, $+1.415$] | $+0.886$ [$+0.398$, $+1.415$] | **$+0.745$ [$+0.280$, $+1.243$]** | yes |
| 15 | I623 | S62 | Tent (1,350 cells, 15 types) Always freeze, column 2 |  | 8.386 | 8.386 | **8.621** | yes |
| 15 | I623 | S62 | Tent (1,350 cells, 15 types) Always freeze, column 3 |  | 0/1350/0 | 0/1350/0 | 0/1350/0 | yes |
| 15 | I623 | S62 | Tent (1,350 cells, 15 types) Always freeze, column 4 |  | 0 | 0 | 0 | yes |
| 15 | I623 | S62 | Tent (1,350 cells, 15 types) Always freeze, column 7 |  | $+8.137$ [$+5.203$, $+11.067$] | $+8.137$ [$+5.203$, $+11.067$] | **$+8.342$ [$+5.354$, $+11.323$]** | yes |
| 16 | I623 | S62 | Tent (1,350 cells, 15 types) Confidence gate, column 2 |  | 1.131 | 1.131 | **1.018** | yes |
| 16 | I623 | S62 | Tent (1,350 cells, 15 types) Confidence gate, column 3 |  | 1349/1/0 | 1349/1/0 | 1349/1/0 | yes |
| 16 | I623 | S62 | Tent (1,350 cells, 15 types) Confidence gate, column 4 |  | 504 | 504 | **496** | yes |
| 16 | I623 | S62 | Tent (1,350 cells, 15 types) Confidence gate, column 7 |  | $+0.882$ [$+0.398$, $+1.404$] | $+0.882$ [$+0.398$, $+1.404$] | **$+0.740$ [$+0.280$, $+1.230$]** | yes |
| 17 | I623 | S62 | Tent (1,350 cells, 15 types) Entropy gate, column 2 |  | 1.135 | 1.135 | **1.023** | yes |
| 17 | I623 | S62 | Tent (1,350 cells, 15 types) Entropy gate, column 3 |  | 1350/0/0 | 1350/0/0 | 1350/0/0 | yes |
| 17 | I623 | S62 | Tent (1,350 cells, 15 types) Entropy gate, column 4 |  | 505 | 505 | **497** | yes |
| 17 | I623 | S62 | Tent (1,350 cells, 15 types) Entropy gate, column 7 |  | $+0.886$ [$+0.398$, $+1.415$] | $+0.886$ [$+0.398$, $+1.415$] | **$+0.745$ [$+0.280$, $+1.243$]** | yes |
| 18 | I623 | S62 | Tent (1,350 cells, 15 types) Drift gate, column 2 |  | 8.386 | 8.386 | **8.621** | yes |
| 18 | I623 | S62 | Tent (1,350 cells, 15 types) Drift gate, column 3 |  | 0/1350/0 | 0/1350/0 | 0/1350/0 | yes |
| 18 | I623 | S62 | Tent (1,350 cells, 15 types) Drift gate, column 4 |  | 0 | 0 | 0 | yes |
| 18 | I623 | S62 | Tent (1,350 cells, 15 types) Drift gate, column 7 |  | $+8.137$ [$+5.203$, $+11.067$] | $+8.137$ [$+5.203$, $+11.067$] | **$+8.342$ [$+5.354$, $+11.323$]** | yes |
| 19 | I623 | S62 | Tent (1,350 cells, 15 types) ATC-style gate, column 2 |  | 1.131 | 1.131 | **1.018** | yes |
| 19 | I623 | S62 | Tent (1,350 cells, 15 types) ATC-style gate, column 3 |  | 1349/1/0 | 1349/1/0 | 1349/1/0 | yes |
| 19 | I623 | S62 | Tent (1,350 cells, 15 types) ATC-style gate, column 4 |  | 504 | 504 | **496** | yes |
| 19 | I623 | S62 | Tent (1,350 cells, 15 types) ATC-style gate, column 7 |  | $+0.882$ [$+0.398$, $+1.404$] | $+0.882$ [$+0.398$, $+1.404$] | **$+0.740$ [$+0.280$, $+1.230$]** | yes |
| 20 | I623 | S62 | Tent (1,350 cells, 15 types) Tuned threshold, confidence drop, column 2 |  | 0.201 | 0.201 | **0.175** | yes |
| 20 | I623 | S62 | Tent (1,350 cells, 15 types) Tuned threshold, confidence drop, column 3 |  | 865/485/0 | 865/485/0 | 865/485/0 | yes |
| 20 | I623 | S62 | Tent (1,350 cells, 15 types) Tuned threshold, confidence drop, column 4 |  | 82 | 82 | **78** | yes |
| 20 | I623 | S62 | Tent (1,350 cells, 15 types) Tuned threshold, confidence drop, column 7 |  | $-0.048$ [$-0.232$, $+0.123$] | $-0.048$ [$-0.232$, $+0.123$] | **$-0.103$ [$-0.288$, $+0.059$]** | yes |
| 21 | I623 | S62 | Tent (1,350 cells, 15 types) Tuned threshold, entropy drop, column 2 |  | 0.141 | 0.141 | **0.150** | yes |
| 21 | I623 | S62 | Tent (1,350 cells, 15 types) Tuned threshold, entropy drop, column 3 |  | 846/504/0 | 846/504/0 | **849/501/0** | yes |
| 21 | I623 | S62 | Tent (1,350 cells, 15 types) Tuned threshold, entropy drop, column 4 |  | 59 | 59 | **64** | yes |
| 21 | I623 | S62 | Tent (1,350 cells, 15 types) Tuned threshold, entropy drop, column 7 |  | $-0.108$ [$-0.259$, $+0.029$] | $-0.108$ [$-0.259$, $+0.029$] | **$-0.128$ [$-0.291$, $+0.016$]** | yes |
| 22 | I623 | S62 | Tent (1,350 cells, 15 types) Tuned threshold, marginal KL, column 2 |  | 0.413 | 0.413 | **0.389** | yes |
| 22 | I623 | S62 | Tent (1,350 cells, 15 types) Tuned threshold, marginal KL, column 3 |  | 863/487/0 | 863/487/0 | **866/484/0** | yes |
| 22 | I623 | S62 | Tent (1,350 cells, 15 types) Tuned threshold, marginal KL, column 4 |  | 123 | 123 | **119** | yes |
| 22 | I623 | S62 | Tent (1,350 cells, 15 types) Tuned threshold, marginal KL, column 7 |  | $+0.164$ [$-0.029$, $+0.395$] | $+0.164$ [$-0.029$, $+0.395$] | **$+0.111$ [$-0.068$, $+0.330$]** | yes |
| 23 | I623 | S62 | Tent (1,350 cells, 15 types) Tuned threshold, balance drop, column 2 |  | 0.076 | 0.076 | **0.121** | yes |
| 23 | I623 | S62 | Tent (1,350 cells, 15 types) Tuned threshold, balance drop, column 3 |  | 820/530/0 | 820/530/0 | **850/500/0** | yes |
| 23 | I623 | S62 | Tent (1,350 cells, 15 types) Tuned threshold, balance drop, column 4 |  | 37 | 37 | **62** | yes |
| 23 | I623 | S62 | Tent (1,350 cells, 15 types) Tuned threshold, balance drop, column 7 |  | $-0.173$ [$-0.312$, $-0.045$] | $-0.173$ [$-0.312$, $-0.045$] | **$-0.158$ [$-0.326$, $+0.002$]** | yes |
| 26 | I623 | S62 | EATA (1,350 cells, 15 types) KGA, D1: random cells, column 2 |  | 0.251 | 0.251 | **0.254** | yes |
| 26 | I623 | S62 | EATA (1,350 cells, 15 types) KGA, D1: random cells, column 3 |  | 850/30/470 | 850/30/470 | **851/15/484** | yes |
| 26 | I623 | S62 | EATA (1,350 cells, 15 types) KGA, D1: random cells, column 4 |  | 0 | 0 | 0 | yes |
| 26 | I623 | S62 | EATA (1,350 cells, 15 types) KGA, D1: random cells, column 5 |  | 90.5 | 90.5 | **91.1** | yes |
| 26 | I623 | S62 | EATA (1,350 cells, 15 types) KGA, D1: random cells, column 6 |  | 74.4--98.9 | 74.4--98.9 | **75.6--97.8** | yes |
| 27 | I623 | S62 | EATA (1,350 cells, 15 types) KGA, D2: radius from seen types, column 2 |  | 0.265 | 0.265 | **0.315** | yes |
| 27 | I623 | S62 | EATA (1,350 cells, 15 types) KGA, D2: radius from seen types, column 3 |  | 852/23/475 | 852/23/475 | **835/25/490** | yes |
| 27 | I623 | S62 | EATA (1,350 cells, 15 types) KGA, D2: radius from seen types, column 4 |  | 0 | 0 | **3** | yes |
| 27 | I623 | S62 | EATA (1,350 cells, 15 types) KGA, D2: radius from seen types, column 5 |  | 81.9 | 81.9 | **81.0** | yes |
| 27 | I623 | S62 | EATA (1,350 cells, 15 types) KGA, D2: radius from seen types, column 6 |  | 30.0--97.8 | 30.0--97.8 | **21.1--98.9** | yes |
| 28 | I623 | S62 | EATA (1,350 cells, 15 types) KGA, D3: radius from held-out types, column 2 |  | 0.499 | 0.499 | **0.512** | yes |
| 28 | I623 | S62 | EATA (1,350 cells, 15 types) KGA, D3: radius from held-out types, column 3 |  | 757/3/590 | 757/3/590 | **749/1/600** | yes |
| 28 | I623 | S62 | EATA (1,350 cells, 15 types) KGA, D3: radius from held-out types, column 4 |  | 0 | 0 | 0 | yes |
| 28 | I623 | S62 | EATA (1,350 cells, 15 types) KGA, D3: radius from held-out types, column 5 |  | 89.9 | 89.9 | **90.0** | yes |
| 28 | I623 | S62 | EATA (1,350 cells, 15 types) KGA, D3: radius from held-out types, column 6 |  | 34.4--100.0 | 34.4--100.0 | **32.2--100.0** | yes |
| 29 | I623 | S62 | EATA (1,350 cells, 15 types) KGA, D3b: disjoint types, mean of 20, column 2 |  | 0.584 | 0.584 | **0.580** | yes |
| 29 | I623 | S62 | EATA (1,350 cells, 15 types) KGA, D3b: disjoint types, mean of 20, column 3 |  | 737/3/610 | 737/3/610 | **737/2/610** | yes |
| 29 | I623 | S62 | EATA (1,350 cells, 15 types) KGA, D3b: disjoint types, mean of 20, column 4 |  | 0.1 | 0.1 | 0.1 | yes |
| 29 | I623 | S62 | EATA (1,350 cells, 15 types) KGA, D3b: disjoint types, mean of 20, column 5 |  | 89.4 | 89.4 | **89.1** | yes |
| 29 | I623 | S62 | EATA (1,350 cells, 15 types) KGA, D3b: disjoint types, mean of 20, column 6 |  | 45.9--100.0 | 45.9--100.0 | **46.1--100.0** | yes |
| 30 | I623 | S62 | EATA (1,350 cells, 15 types) \quad range over the 20 divisions, column 2 |  | 0.450--0.894 | 0.450--0.894 | **0.463--0.857** | yes |
| 30 | I623 | S62 | EATA (1,350 cells, 15 types) \quad range over the 20 divisions, column 3 |  | 652--786 / 0--10 / 562--698 | 652--786 / 0--10 / 562--698 | **660--780 / 0--8 / 570--690** | yes |
| 30 | I623 | S62 | EATA (1,350 cells, 15 types) \quad range over the 20 divisions, column 4 |  | 0--1 | 0--1 | **0--2** | yes |
| 30 | I623 | S62 | EATA (1,350 cells, 15 types) \quad range over the 20 divisions, column 5 |  | 86.0--95.5 | 86.0--95.5 | **85.7--94.3** | yes |
| 30 | I623 | S62 | EATA (1,350 cells, 15 types) \quad range over the 20 divisions, column 6 |  | 18.9--100.0 | 18.9--100.0 | **16.7--100.0** | yes |
| 31 | I623 | S62 | EATA (1,350 cells, 15 types) Point rule, type held out, column 2 |  | 0.029 | 0.029 | **0.027** | yes |
| 31 | I623 | S62 | EATA (1,350 cells, 15 types) Point rule, type held out, column 3 |  | 1102/248/0 | 1102/248/0 | **1097/253/0** | yes |
| 31 | I623 | S62 | EATA (1,350 cells, 15 types) Point rule, type held out, column 4 |  | 38 | 38 | **35** | yes |
| 31 | I623 | S62 | EATA (1,350 cells, 15 types) Point rule, type held out, column 7 |  | $-0.470$ [$-0.636$, $-0.302$] | $-0.470$ [$-0.636$, $-0.302$] | **$-0.485$ [$-0.662$, $-0.305$]** | yes |
| 32 | I623 | S62 | EATA (1,350 cells, 15 types) Always adapt, column 2 |  | 0.291 | 0.291 | **0.283** | yes |
| 32 | I623 | S62 | EATA (1,350 cells, 15 types) Always adapt, column 3 |  | 1350/0/0 | 1350/0/0 | 1350/0/0 | yes |
| 32 | I623 | S62 | EATA (1,350 cells, 15 types) Always adapt, column 4 |  | 260 | 260 | **261** | yes |
| 32 | I623 | S62 | EATA (1,350 cells, 15 types) Always adapt, column 7 |  | $-0.209$ [$-0.463$, $+0.039$] | $-0.209$ [$-0.463$, $+0.039$] | **$-0.229$ [$-0.493$, $+0.028$]** | yes |
| 33 | I623 | S62 | EATA (1,350 cells, 15 types) Always freeze, column 2 |  | 10.457 | 10.457 | **10.465** | yes |
| 33 | I623 | S62 | EATA (1,350 cells, 15 types) Always freeze, column 3 |  | 0/1350/0 | 0/1350/0 | 0/1350/0 | yes |
| 33 | I623 | S62 | EATA (1,350 cells, 15 types) Always freeze, column 4 |  | 0 | 0 | 0 | yes |
| 33 | I623 | S62 | EATA (1,350 cells, 15 types) Always freeze, column 7 |  | $+9.957$ [$+6.640$, $+13.190$] | $+9.957$ [$+6.640$, $+13.190$] | **$+9.953$ [$+6.632$, $+13.186$]** | yes |
| 34 | I623 | S62 | EATA (1,350 cells, 15 types) Confidence gate, column 2 |  | 0.163 | 0.163 | **0.165** | yes |
| 34 | I623 | S62 | EATA (1,350 cells, 15 types) Confidence gate, column 3 |  | 1260/90/0 | 1260/90/0 | **1265/85/0** | yes |
| 34 | I623 | S62 | EATA (1,350 cells, 15 types) Confidence gate, column 4 |  | 174 | 174 | **181** | yes |
| 34 | I623 | S62 | EATA (1,350 cells, 15 types) Confidence gate, column 7 |  | $-0.336$ [$-0.536$, $-0.141$] | $-0.336$ [$-0.536$, $-0.141$] | **$-0.347$ [$-0.557$, $-0.142$]** | yes |
| 35 | I623 | S62 | EATA (1,350 cells, 15 types) Entropy gate, column 2 |  | 0.172 | 0.172 | **0.171** | yes |
| 35 | I623 | S62 | EATA (1,350 cells, 15 types) Entropy gate, column 3 |  | 1265/85/0 | 1265/85/0 | **1268/82/0** | yes |
| 35 | I623 | S62 | EATA (1,350 cells, 15 types) Entropy gate, column 4 |  | 180 | 180 | **184** | yes |
| 35 | I623 | S62 | EATA (1,350 cells, 15 types) Entropy gate, column 7 |  | $-0.327$ [$-0.526$, $-0.131$] | $-0.327$ [$-0.526$, $-0.131$] | **$-0.341$ [$-0.555$, $-0.131$]** | yes |
| 36 | I623 | S62 | EATA (1,350 cells, 15 types) Drift gate, column 2 |  | 10.457 | 10.457 | **10.465** | yes |
| 36 | I623 | S62 | EATA (1,350 cells, 15 types) Drift gate, column 3 |  | 0/1350/0 | 0/1350/0 | 0/1350/0 | yes |
| 36 | I623 | S62 | EATA (1,350 cells, 15 types) Drift gate, column 4 |  | 0 | 0 | 0 | yes |
| 36 | I623 | S62 | EATA (1,350 cells, 15 types) Drift gate, column 7 |  | $+9.957$ [$+6.640$, $+13.190$] | $+9.957$ [$+6.640$, $+13.190$] | **$+9.953$ [$+6.632$, $+13.186$]** | yes |
| 37 | I623 | S62 | EATA (1,350 cells, 15 types) ATC-style gate, column 2 |  | 0.147 | 0.147 | **0.141** | yes |
| 37 | I623 | S62 | EATA (1,350 cells, 15 types) ATC-style gate, column 3 |  | 1249/101/0 | 1249/101/0 | **1246/104/0** | yes |
| 37 | I623 | S62 | EATA (1,350 cells, 15 types) ATC-style gate, column 4 |  | 164 | 164 | **163** | yes |
| 37 | I623 | S62 | EATA (1,350 cells, 15 types) ATC-style gate, column 7 |  | $-0.352$ [$-0.547$, $-0.161$] | $-0.352$ [$-0.547$, $-0.161$] | **$-0.371$ [$-0.578$, $-0.164$]** | yes |
| 38 | I623 | S62 | EATA (1,350 cells, 15 types) Tuned threshold, confidence drop, column 2 |  | 0.090 | 0.090 | **0.099** | yes |
| 38 | I623 | S62 | EATA (1,350 cells, 15 types) Tuned threshold, confidence drop, column 3 |  | 1107/243/0 | 1107/243/0 | **1105/245/0** | yes |
| 38 | I623 | S62 | EATA (1,350 cells, 15 types) Tuned threshold, confidence drop, column 4 |  | 68 | 68 | **70** | yes |
| 38 | I623 | S62 | EATA (1,350 cells, 15 types) Tuned threshold, confidence drop, column 7 |  | $-0.409$ [$-0.586$, $-0.223$] | $-0.409$ [$-0.586$, $-0.223$] | **$-0.413$ [$-0.599$, $-0.221$]** | yes |
| 39 | I623 | S62 | EATA (1,350 cells, 15 types) Tuned threshold, entropy drop, column 2 |  | 0.092 | 0.092 | **0.095** | yes |
| 39 | I623 | S62 | EATA (1,350 cells, 15 types) Tuned threshold, entropy drop, column 3 |  | 1131/219/0 | 1131/219/0 | **1132/218/0** | yes |
| 39 | I623 | S62 | EATA (1,350 cells, 15 types) Tuned threshold, entropy drop, column 4 |  | 79 | 79 | **84** | yes |
| 39 | I623 | S62 | EATA (1,350 cells, 15 types) Tuned threshold, entropy drop, column 7 |  | $-0.407$ [$-0.586$, $-0.221$] | $-0.407$ [$-0.586$, $-0.221$] | **$-0.417$ [$-0.607$, $-0.223$]** | yes |
| 40 | I623 | S62 | EATA (1,350 cells, 15 types) Tuned threshold, marginal KL, column 2 |  | 0.218 | 0.218 | **0.208** | yes |
| 40 | I623 | S62 | EATA (1,350 cells, 15 types) Tuned threshold, marginal KL, column 3 |  | 1139/211/0 | 1139/211/0 | **1093/257/0** | yes |
| 40 | I623 | S62 | EATA (1,350 cells, 15 types) Tuned threshold, marginal KL, column 4 |  | 118 | 118 | **92** | yes |
| 40 | I623 | S62 | EATA (1,350 cells, 15 types) Tuned threshold, marginal KL, column 7 |  | $-0.281$ [$-0.483$, $-0.089$] | $-0.281$ [$-0.483$, $-0.089$] | **$-0.304$ [$-0.503$, $-0.114$]** | yes |
| 41 | I623 | S62 | EATA (1,350 cells, 15 types) Tuned threshold, balance drop, column 2 |  | 0.079 | 0.079 | **0.075** | yes |
| 41 | I623 | S62 | EATA (1,350 cells, 15 types) Tuned threshold, balance drop, column 3 |  | 1079/271/0 | 1079/271/0 | **1085/265/0** | yes |
| 41 | I623 | S62 | EATA (1,350 cells, 15 types) Tuned threshold, balance drop, column 4 |  | 47 | 47 | **53** | yes |
| 41 | I623 | S62 | EATA (1,350 cells, 15 types) Tuned threshold, balance drop, column 7 |  | $-0.420$ [$-0.587$, $-0.254$] | $-0.420$ [$-0.587$, $-0.254$] | **$-0.437$ [$-0.607$, $-0.266$]** | yes |
| 44 | I623 | S62 | SAR (1,350 cells, 15 types) KGA, D1: random cells, column 2 |  | 0.188 | 0.188 | **0.163** | yes |
| 44 | I623 | S62 | SAR (1,350 cells, 15 types) KGA, D1: random cells, column 3 |  | 86/1155/109 | 86/1155/109 | **1117/0/233** | yes |
| 44 | I623 | S62 | SAR (1,350 cells, 15 types) KGA, D1: random cells, column 4 |  | 4 | 4 | **0** | yes |
| 44 | I623 | S62 | SAR (1,350 cells, 15 types) KGA, D1: random cells, column 5 |  | 89.1 | 89.1 | **89.5** | yes |
| 44 | I623 | S62 | SAR (1,350 cells, 15 types) KGA, D1: random cells, column 6 |  | 68.9--98.9 | 68.9--98.9 | **61.1--100.0** | yes |
| 45 | I623 | S62 | SAR (1,350 cells, 15 types) KGA, D2: radius from seen types, column 2 |  | 0.217 | 0.217 | **0.266** | yes |
| 45 | I623 | S62 | SAR (1,350 cells, 15 types) KGA, D2: radius from seen types, column 3 |  | 72/1159/119 | 72/1159/119 | **1074/0/276** | yes |
| 45 | I623 | S62 | SAR (1,350 cells, 15 types) KGA, D2: radius from seen types, column 4 |  | 1 | 1 | **0** | yes |
| 45 | I623 | S62 | SAR (1,350 cells, 15 types) KGA, D2: radius from seen types, column 5 |  | 85.6 | 85.6 | **75.6** | yes |
| 45 | I623 | S62 | SAR (1,350 cells, 15 types) KGA, D2: radius from seen types, column 6 |  | 64.4--100.0 | 64.4--100.0 | **15.6--98.9** | yes |
| 46 | I623 | S62 | SAR (1,350 cells, 15 types) KGA, D3: radius from held-out types, column 2 |  | 0.269 | 0.269 | **0.850** | yes |
| 46 | I623 | S62 | SAR (1,350 cells, 15 types) KGA, D3: radius from held-out types, column 3 |  | 57/1146/147 | 57/1146/147 | **834/0/516** | yes |
| 46 | I623 | S62 | SAR (1,350 cells, 15 types) KGA, D3: radius from held-out types, column 4 |  | 0 | 0 | 0 | yes |
| 46 | I623 | S62 | SAR (1,350 cells, 15 types) KGA, D3: radius from held-out types, column 5 |  | 90.7 | 90.7 | **89.3** | yes |
| 46 | I623 | S62 | SAR (1,350 cells, 15 types) KGA, D3: radius from held-out types, column 6 |  | 67.8--100.0 | 67.8--100.0 | **33.3--100.0** | yes |
| 47 | I623 | S62 | SAR (1,350 cells, 15 types) KGA, D3b: disjoint types, mean of 20, column 2 |  | 0.416 | 0.416 | **0.936** | yes |
| 47 | I623 | S62 | SAR (1,350 cells, 15 types) KGA, D3b: disjoint types, mean of 20, column 3 |  | 36/1140/174 | 36/1140/174 | **824/0/526** | yes |
| 47 | I623 | S62 | SAR (1,350 cells, 15 types) KGA, D3b: disjoint types, mean of 20, column 4 |  | 0.1 | 0.1 | **0.0** | yes |
| 47 | I623 | S62 | SAR (1,350 cells, 15 types) KGA, D3b: disjoint types, mean of 20, column 5 |  | 90.0 | 90.0 | **88.3** | yes |
| 47 | I623 | S62 | SAR (1,350 cells, 15 types) KGA, D3b: disjoint types, mean of 20, column 6 |  | 64.7--99.9 | 64.7--99.9 | **39.5--100.0** | yes |
| 48 | I623 | S62 | SAR (1,350 cells, 15 types) \quad range over the 20 divisions, column 2 |  | 0.303--0.567 | 0.303--0.567 | **0.607--1.419** | yes |
| 48 | I623 | S62 | SAR (1,350 cells, 15 types) \quad range over the 20 divisions, column 3 |  | 24--53 / 1105--1164 / 141--217 | 24--53 / 1105--1164 / 141--217 | **709--906 / 0 / 444--641** | yes |
| 48 | I623 | S62 | SAR (1,350 cells, 15 types) \quad range over the 20 divisions, column 4 |  | 0--1 | 0--1 | **0** | yes |
| 48 | I623 | S62 | SAR (1,350 cells, 15 types) \quad range over the 20 divisions, column 5 |  | 86.4--93.5 | 86.4--93.5 | **83.7--95.6** | yes |
| 48 | I623 | S62 | SAR (1,350 cells, 15 types) \quad range over the 20 divisions, column 6 |  | 58.9--100.0 | 58.9--100.0 | **15.6--100.0** | yes |
| 49 | I623 | S62 | SAR (1,350 cells, 15 types) Point rule, type held out, column 2 |  | 0.049 | 0.049 | **0.016** | yes |
| 49 | I623 | S62 | SAR (1,350 cells, 15 types) Point rule, type held out, column 3 |  | 135/1215/0 | 135/1215/0 | **1324/26/0** | yes |
| 49 | I623 | S62 | SAR (1,350 cells, 15 types) Point rule, type held out, column 4 |  | 11 | 11 | **48** | yes |
| 49 | I623 | S62 | SAR (1,350 cells, 15 types) Point rule, type held out, column 7 |  | $-0.221$ [$-0.462$, $-0.023$] | $-0.221$ [$-0.462$, $-0.023$] | **$-0.834$ [$-1.160$, $-0.514$]** | yes |
| 50 | I623 | S62 | SAR (1,350 cells, 15 types) Always adapt, column 2 |  | 19.350 | 19.350 | **0.018** | yes |
| 50 | I623 | S62 | SAR (1,350 cells, 15 types) Always adapt, column 3 |  | 1350/0/0 | 1350/0/0 | 1350/0/0 | yes |
| 50 | I623 | S62 | SAR (1,350 cells, 15 types) Always adapt, column 4 |  | 1206 | 1206 | **64** | yes |
| 50 | I623 | S62 | SAR (1,350 cells, 15 types) Always adapt, column 7 |  | $+19.081$ [$+15.672$, $+22.342$] | $+19.081$ [$+15.672$, $+22.342$] | **$-0.832$ [$-1.156$, $-0.513$]** | yes |
| 51 | I623 | S62 | SAR (1,350 cells, 15 types) Always freeze, column 2 |  | 0.955 | 0.955 | **12.399** | yes |
| 51 | I623 | S62 | SAR (1,350 cells, 15 types) Always freeze, column 3 |  | 0/1350/0 | 0/1350/0 | 0/1350/0 | yes |
| 51 | I623 | S62 | SAR (1,350 cells, 15 types) Always freeze, column 4 |  | 0 | 0 | 0 | yes |
| 51 | I623 | S62 | SAR (1,350 cells, 15 types) Always freeze, column 7 |  | $+0.686$ [$+0.068$, $+1.631$] | $+0.686$ [$+0.068$, $+1.631$] | **$+11.548$ [$+7.975$, $+14.983$]** | yes |
| 52 | I623 | S62 | SAR (1,350 cells, 15 types) Confidence gate, column 2 |  | 0.529 | 0.529 | **0.746** | yes |
| 52 | I623 | S62 | SAR (1,350 cells, 15 types) Confidence gate, column 3 |  | 19/1331/0 | 19/1331/0 | **986/364/0** | yes |
| 52 | I623 | S62 | SAR (1,350 cells, 15 types) Confidence gate, column 4 |  | 1 | 1 | **0** | yes |
| 52 | I623 | S62 | SAR (1,350 cells, 15 types) Confidence gate, column 7 |  | $+0.259$ [$-0.006$, $+0.660$] | $+0.259$ [$-0.006$, $+0.660$] | **$-0.104$ [$-0.730$, $+0.858$]** | yes |
| 53 | I623 | S62 | SAR (1,350 cells, 15 types) Entropy gate, column 2 |  | 0.511 | 0.511 | **0.840** | yes |
| 53 | I623 | S62 | SAR (1,350 cells, 15 types) Entropy gate, column 3 |  | 19/1331/0 | 19/1331/0 | **935/415/0** | yes |
| 53 | I623 | S62 | SAR (1,350 cells, 15 types) Entropy gate, column 4 |  | 0 | 0 | 0 | yes |
| 53 | I623 | S62 | SAR (1,350 cells, 15 types) Entropy gate, column 7 |  | $+0.242$ [$-0.018$, $+0.634$] | $+0.242$ [$-0.018$, $+0.634$] | **$-0.010$ [$-0.532$, $+0.816$]** | yes |
| 54 | I623 | S62 | SAR (1,350 cells, 15 types) Drift gate, column 2 |  | 0.955 | 0.955 | **1.132** | yes |
| 54 | I623 | S62 | SAR (1,350 cells, 15 types) Drift gate, column 3 |  | 0/1350/0 | 0/1350/0 | **1320/30/0** | yes |
| 54 | I623 | S62 | SAR (1,350 cells, 15 types) Drift gate, column 4 |  | 0 | 0 | **64** | yes |
| 54 | I623 | S62 | SAR (1,350 cells, 15 types) Drift gate, column 7 |  | $+0.686$ [$+0.068$, $+1.631$] | $+0.686$ [$+0.068$, $+1.631$] | **$+0.282$ [$-1.118$, $+2.778$]** | yes |
| 55 | I623 | S62 | SAR (1,350 cells, 15 types) ATC-style gate, column 2 |  | 0.529 | 0.529 | **1.646** | yes |
| 55 | I623 | S62 | SAR (1,350 cells, 15 types) ATC-style gate, column 3 |  | 19/1331/0 | 19/1331/0 | **940/410/0** | yes |
| 55 | I623 | S62 | SAR (1,350 cells, 15 types) ATC-style gate, column 4 |  | 1 | 1 | **0** | yes |
| 55 | I623 | S62 | SAR (1,350 cells, 15 types) ATC-style gate, column 7 |  | $+0.259$ [$-0.006$, $+0.660$] | $+0.259$ [$-0.006$, $+0.660$] | **$+0.796$ [$-0.633$, $+2.771$]** | yes |
| 56 | I623 | S62 | SAR (1,350 cells, 15 types) Tuned threshold, confidence drop, column 2 |  | 0.529 | 0.529 | **0.016** | yes |
| 56 | I623 | S62 | SAR (1,350 cells, 15 types) Tuned threshold, confidence drop, column 3 |  | 19/1331/0 | 19/1331/0 | **1330/20/0** | yes |
| 56 | I623 | S62 | SAR (1,350 cells, 15 types) Tuned threshold, confidence drop, column 4 |  | 1 | 1 | **50** | yes |
| 56 | I623 | S62 | SAR (1,350 cells, 15 types) Tuned threshold, confidence drop, column 7 |  | $+0.259$ [$-0.006$, $+0.660$] | $+0.259$ [$-0.006$, $+0.660$] | **$-0.835$ [$-1.160$, $-0.515$]** | yes |
| 57 | I623 | S62 | SAR (1,350 cells, 15 types) Tuned threshold, entropy drop, column 2 |  | 0.654 | 0.654 | **0.015** | yes |
| 57 | I623 | S62 | SAR (1,350 cells, 15 types) Tuned threshold, entropy drop, column 3 |  | 70/1280/0 | 70/1280/0 | **1300/50/0** | yes |
| 57 | I623 | S62 | SAR (1,350 cells, 15 types) Tuned threshold, entropy drop, column 4 |  | 31 | 31 | **32** | yes |
| 57 | I623 | S62 | SAR (1,350 cells, 15 types) Tuned threshold, entropy drop, column 7 |  | $+0.385$ [$+0.140$, $+0.673$] | $+0.385$ [$+0.140$, $+0.673$] | **$-0.835$ [$-1.162$, $-0.516$]** | yes |
| 58 | I623 | S62 | SAR (1,350 cells, 15 types) Tuned threshold, marginal KL, column 2 |  | 0.292 | 0.292 | **0.013** | yes |
| 58 | I623 | S62 | SAR (1,350 cells, 15 types) Tuned threshold, marginal KL, column 3 |  | 176/1174/0 | 176/1174/0 | **1293/57/0** | yes |
| 58 | I623 | S62 | SAR (1,350 cells, 15 types) Tuned threshold, marginal KL, column 4 |  | 50 | 50 | **28** | yes |
| 58 | I623 | S62 | SAR (1,350 cells, 15 types) Tuned threshold, marginal KL, column 7 |  | $+0.023$ [$-0.360$, $+0.509$] | $+0.023$ [$-0.360$, $+0.509$] | **$-0.837$ [$-1.164$, $-0.519$]** | yes |
| 59 | I623 | S62 | SAR (1,350 cells, 15 types) Tuned threshold, balance drop, column 2 |  | 0.493 | 0.493 | **0.014** | yes |
| 59 | I623 | S62 | SAR (1,350 cells, 15 types) Tuned threshold, balance drop, column 3 |  | 93/1257/0 | 93/1257/0 | **1283/67/0** | yes |
| 59 | I623 | S62 | SAR (1,350 cells, 15 types) Tuned threshold, balance drop, column 4 |  | 33 | 33 | **23** | yes |
| 59 | I623 | S62 | SAR (1,350 cells, 15 types) Tuned threshold, balance drop, column 7 |  | $+0.223$ [$-0.085$, $+0.636$] | $+0.223$ [$-0.085$, $+0.636$] | **$-0.836$ [$-1.163$, $-0.517$]** | yes |

### supp/tab_n17.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
|  | I624 | S64 | , CIFAR-10-C Tent, column 2 |  | 1 | 1 | 1 | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 3 |  | 0.215 | 0.215 | **0.221** | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 4 |  | 0.142 | 0.142 | **0.098** | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 5 |  | 0.075 | 0.075 | **0.072** | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 6 |  | 0.082 | 0.082 | **0.066** | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 7 |  | 0.798 | 0.798 | **0.792** | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 8 |  | 12.394 | 12.394 | **12.409** | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 9 |  | $-0.141$ [$-0.308$, $+0.008$] | $-0.141$ [$-0.308$, $+0.008$] | **$-0.149$ [$-0.323$, $+0.007$]** | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 10 |  | $-0.067$ [$-0.205$, $+0.034$] | $-0.067$ [$-0.205$, $+0.034$] | **$-0.026$ [$-0.102$, $+0.040$]** | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 2 |  | 5 | 5 | 5 | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 3 |  | 0.215 | 0.215 | **0.221** | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 4 |  | 0.143 | 0.143 | **0.099** | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 5 |  | 0.287 | 0.287 | **0.269** | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 6 |  | 0.226 | 0.226 | **0.229** | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 7 |  | 3.988 | 3.988 | **3.958** | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 8 |  | 12.394 | 12.394 | **12.409** | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 9 |  | $+0.072$ [$-0.181$, $+0.293$] | $+0.072$ [$-0.181$, $+0.293$] | **$+0.047$ [$-0.192$, $+0.242$]** | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 10 |  | $+0.144$ [$-0.129$, $+0.457$] | $+0.144$ [$-0.129$, $+0.457$] | **$+0.170$ [$-0.040$, $+0.424$]** | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 2 |  | 20 | 20 | 20 | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 3 |  | 0.215 | 0.215 | **0.221** | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 4 |  | 0.146 | 0.146 | **0.102** | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 5 |  | 1.083 | 1.083 | **1.007** | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 6 |  | 0.233 | 0.233 | **0.237** | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 7 |  | 15.951 | 15.951 | **15.831** | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 8 |  | 12.394 | 12.394 | **12.409** | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 9 |  | $+0.868$ [$+0.046$, $+1.922$] | $+0.868$ [$+0.046$, $+1.922$] | **$+0.786$ [$+0.045$, $+1.715$]** | yes |
|  | I624 | S64 | , CIFAR-10-C Tent, column 10 |  | $+0.936$ [$+0.082$, $+2.105$] | $+0.936$ [$+0.082$, $+2.105$] | **$+0.905$ [$+0.157$, $+1.913$]** | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 2 |  | 1 | 1 | 1 | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 3 |  | 0.154 | 0.154 | **0.149** | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 4 |  | 0.089 | 0.089 | **0.085** | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 5 |  | 0.031 | 0.031 | **0.033** | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 6 |  | 0.029 | 0.029 | **0.037** | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 7 |  | 0.328 | 0.328 | **0.326** | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 8 |  | 13.134 | 13.134 | **13.138** | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 9 |  | $-0.123$ [$-0.293$, $-0.008$] | $-0.123$ [$-0.293$, $-0.008$] | **$-0.116$ [$-0.280$, $-0.005$]** | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 10 |  | $-0.059$ [$-0.113$, $-0.005$] | $-0.059$ [$-0.113$, $-0.005$] | **$-0.053$ [$-0.099$, $-0.006$]** | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 2 |  | 5 | 5 | 5 | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 3 |  | 0.156 | 0.156 | **0.151** | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 4 |  | 0.091 | 0.091 | **0.087** | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 5 |  | 0.108 | 0.108 | **0.113** | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 6 |  | 0.066 | 0.066 | **0.067** | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 7 |  | 1.638 | 1.638 | **1.632** | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 8 |  | 13.134 | 13.134 | **13.138** | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 9 |  | $-0.048$ [$-0.237$, $+0.107$] | $-0.048$ [$-0.237$, $+0.107$] | **$-0.037$ [$-0.205$, $+0.096$]** | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 10 |  | $+0.016$ [$-0.055$, $+0.116$] | $+0.016$ [$-0.055$, $+0.116$] | **$+0.026$ [$-0.026$, $+0.103$]** | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 2 |  | 20 | 20 | 20 | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 3 |  | 0.162 | 0.162 | **0.157** | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 4 |  | 0.099 | 0.099 | **0.095** | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 5 |  | 0.397 | 0.397 | **0.416** | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 6 |  | 0.094 | 0.094 | **0.086** | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 7 |  | 6.553 | 6.553 | **6.526** | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 8 |  | 13.134 | 13.134 | **13.138** | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 9 |  | $+0.235$ [$-0.036$, $+0.577$] | $+0.235$ [$-0.036$, $+0.577$] | **$+0.259$ [$+0.037$, $+0.520$]** | yes |
|  | I624 | S64 | , CIFAR-10-C EATA, column 10 |  | $+0.298$ [$+0.089$, $+0.606$] | $+0.298$ [$+0.089$, $+0.606$] | **$+0.321$ [$+0.123$, $+0.556$]** | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 2 |  | 1 | 1 | 1 | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 3 |  | 0.129 | 0.129 | **0.134** | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 4 |  | 0.082 | 0.082 | **0.078** | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 5 |  | 0.034 | 0.034 | 0.034 | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 6 |  | 0.034 | 0.034 | 0.034 | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 7 |  | 0.034 | 0.034 | 0.034 | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 8 |  | 14.047 | 14.047 | 14.047 | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 9 |  | $-0.095$ [$-0.204$, $+0.002$] | $-0.095$ [$-0.204$, $+0.002$] | **$-0.101$ [$-0.222$, $+0.002$]** | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 10 |  | $-0.048$ [$-0.133$, $+0.002$] | $-0.048$ [$-0.133$, $+0.002$] | **$-0.045$ [$-0.128$, $+0.002$]** | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 2 |  | 5 | 5 | 5 | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 3 |  | 0.129 | 0.129 | **0.135** | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 4 |  | 0.084 | 0.084 | **0.081** | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 5 |  | 0.168 | 0.168 | 0.168 | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 6 |  | 0.047 | 0.047 | 0.047 | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 7 |  | 0.168 | 0.168 | 0.168 | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 8 |  | 14.047 | 14.047 | 14.047 | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 9 |  | $+0.039$ [$-0.154$, $+0.231$] | $+0.039$ [$-0.154$, $+0.231$] | **$+0.033$ [$-0.166$, $+0.232$]** | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 10 |  | $+0.083$ [$-0.065$, $+0.232$] | $+0.083$ [$-0.065$, $+0.232$] | **$+0.086$ [$-0.059$, $+0.234$]** | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 2 |  | 20 | 20 | 20 | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 3 |  | 0.131 | 0.131 | **0.137** | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 4 |  | 0.094 | 0.094 | **0.093** | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 5 |  | 0.671 | 0.671 | 0.671 | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 6 |  | 0.108 | 0.108 | 0.108 | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 7 |  | 0.671 | 0.671 | 0.671 | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 8 |  | 14.047 | 14.047 | 14.047 | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 9 |  | $+0.540$ [$-0.057$, $+1.150$] | $+0.540$ [$-0.057$, $+1.150$] | **$+0.534$ [$-0.069$, $+1.150$]** | yes |
|  | I624 | S64 | , CIFAR-10-C SAR, column 10 |  | $+0.577$ [$+0.026$, $+1.141$] | $+0.577$ [$+0.026$, $+1.141$] | **$+0.578$ [$+0.028$, $+1.142$]** | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 2 |  | 1 | 1 | 1 | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 3 |  | 1.446 | 1.446 | 1.446 | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 4 |  | 1.446 | 1.446 | 1.446 | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 5 |  | 0.787 | 0.787 | 0.787 | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 6 |  | 0.736 | 0.736 | 0.736 | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 7 |  | 1.906 | 1.906 | 1.906 | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 8 |  | 1.446 | 1.446 | 1.446 | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 9 |  | $-0.660$ [$-1.257$, $-0.262$] | $-0.660$ [$-1.257$, $-0.262$] | $-0.660$ [$-1.257$, $-0.262$] | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 10 |  | $-0.660$ [$-1.257$, $-0.262$] | $-0.660$ [$-1.257$, $-0.262$] | $-0.660$ [$-1.257$, $-0.262$] | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 2 |  | 5 | 5 | 5 | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 3 |  | 1.446 | 1.446 | 1.446 | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 4 |  | 1.446 | 1.446 | 1.446 | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 5 |  | 2.191 | 2.191 | 2.191 | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 6 |  | 1.376 | 1.376 | 1.376 | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 7 |  | 9.531 | 9.531 | 9.531 | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 8 |  | 1.446 | 1.446 | 1.446 | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 9 |  | $+0.745$ [$-0.253$, $+2.069$] | $+0.745$ [$-0.253$, $+2.069$] | $+0.745$ [$-0.253$, $+2.069$] | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 10 |  | $+0.745$ [$-0.253$, $+2.069$] | $+0.745$ [$-0.253$, $+2.069$] | $+0.745$ [$-0.253$, $+2.069$] | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 2 |  | 20 | 20 | 20 | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 3 |  | 1.446 | 1.446 | 1.446 | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 4 |  | 1.446 | 1.446 | 1.446 | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 5 |  | 7.458 | 7.458 | 7.458 | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 6 |  | 2.604 | 2.604 | 2.604 | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 7 |  | 38.122 | 38.122 | 38.122 | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 8 |  | 1.446 | 1.446 | 1.446 | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 9 |  | $+6.011$ [$+3.514$, $+10.811$] | $+6.011$ [$+3.514$, $+10.811$] | $+6.011$ [$+3.514$, $+10.811$] | yes |
|  | I624 | S64 | , ImageNet-C Tent, column 10 |  | $+6.011$ [$+3.514$, $+10.811$] | $+6.011$ [$+3.514$, $+10.811$] | $+6.011$ [$+3.514$, $+10.811$] | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 2 |  | 1 | 1 | 1 | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 3 |  | 0.694 | 0.694 | 0.694 | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 4 |  | 1.879 | 1.879 | 1.879 | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 5 |  | 0.010 | 0.010 | 0.010 | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 6 |  | 0.444 | 0.444 | 0.444 | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 7 |  | 0.010 | 0.010 | 0.010 | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 8 |  | 3.419 | 3.419 | 3.419 | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 9 |  | $-0.684$ [$-1.287$, $-0.043$] | $-0.684$ [$-1.287$, $-0.043$] | $-0.684$ [$-1.287$, $-0.043$] | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 10 |  | $-1.869$ [$-4.194$, $-0.126$] | $-1.869$ [$-4.194$, $-0.126$] | $-1.869$ [$-4.194$, $-0.126$] | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 2 |  | 5 | 5 | 5 | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 3 |  | 0.694 | 0.694 | 0.694 | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 4 |  | 1.879 | 1.879 | 1.879 | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 5 |  | 0.048 | 0.048 | 0.048 | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 6 |  | 0.444 | 0.444 | 0.444 | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 7 |  | 0.048 | 0.048 | 0.048 | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 8 |  | 3.419 | 3.419 | 3.419 | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 9 |  | $-0.646$ [$-1.171$, $-0.043$] | $-0.646$ [$-1.171$, $-0.043$] | $-0.646$ [$-1.171$, $-0.043$] | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 10 |  | $-1.831$ [$-4.194$, $-0.126$] | $-1.831$ [$-4.194$, $-0.126$] | $-1.831$ [$-4.194$, $-0.126$] | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 2 |  | 20 | 20 | 20 | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 3 |  | 0.694 | 0.694 | 0.694 | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 4 |  | 1.879 | 1.879 | 1.879 | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 5 |  | 0.193 | 0.193 | 0.193 | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 6 |  | 0.444 | 0.444 | 0.444 | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 7 |  | 0.193 | 0.193 | 0.193 | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 8 |  | 3.419 | 3.419 | 3.419 | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 9 |  | $-0.501$ [$-0.738$, $-0.043$] | $-0.501$ [$-0.738$, $-0.043$] | $-0.501$ [$-0.738$, $-0.043$] | yes |
|  | I624 | S64 | , ImageNet-C EATA, column 10 |  | $-1.686$ [$-4.194$, $-0.126$] | $-1.686$ [$-4.194$, $-0.126$] | $-1.686$ [$-4.194$, $-0.126$] | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 2 |  | 1 | 1 | 1 | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 3 |  | 2.599 | 2.599 | 2.599 | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 4 |  | 1.875 | 1.875 | 1.875 | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 5 |  | 0.000 | 0.000 | 0.000 | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 6 |  | 0.211 | 0.211 | 0.211 | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 7 |  | 5.293 | 5.293 | 5.293 | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 8 |  | 3.189 | 3.189 | 3.189 | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 9 |  | $-2.599$ [$-3.827$, $-0.667$] | $-2.599$ [$-3.827$, $-0.667$] | $-2.599$ [$-3.827$, $-0.667$] | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 10 |  | $-1.875$ [$-3.827$, $-0.434$] | $-1.875$ [$-3.827$, $-0.434$] | $-1.875$ [$-3.827$, $-0.434$] | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 2 |  | 5 | 5 | 5 | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 3 |  | 2.599 | 2.599 | 2.599 | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 4 |  | 1.875 | 1.875 | 1.875 | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 5 |  | 0.000 | 0.000 | 0.000 | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 6 |  | 0.211 | 0.211 | 0.211 | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 7 |  | 26.467 | 26.467 | 26.467 | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 8 |  | 3.189 | 3.189 | 3.189 | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 9 |  | $-2.599$ [$-3.827$, $-0.667$] | $-2.599$ [$-3.827$, $-0.667$] | $-2.599$ [$-3.827$, $-0.667$] | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 10 |  | $-1.875$ [$-3.827$, $-0.434$] | $-1.875$ [$-3.827$, $-0.434$] | $-1.875$ [$-3.827$, $-0.434$] | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 2 |  | 20 | 20 | 20 | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 3 |  | 2.599 | 2.599 | 2.599 | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 4 |  | 1.875 | 1.875 | 1.875 | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 5 |  | 0.000 | 0.000 | 0.000 | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 6 |  | 0.211 | 0.211 | 0.211 | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 7 |  | 105.867 | 105.867 | 105.867 | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 8 |  | 3.189 | 3.189 | 3.189 | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 9 |  | $-2.599$ [$-3.827$, $-0.667$] | $-2.599$ [$-3.827$, $-0.667$] | $-2.599$ [$-3.827$, $-0.667$] | yes |
|  | I624 | S64 | , ImageNet-C SAR, column 10 |  | $-1.875$ [$-3.827$, $-0.434$] | $-1.875$ [$-3.827$, $-0.434$] | $-1.875$ [$-3.827$, $-0.434$] | yes |
|  | I624 | S64 | , Pooled-seed study (Table 11), type held out, constant radius, column 2 |  | 3.65 | 3.65 | **4.04** | yes |
|  | I624 | S64 | , Pooled-seed study (Table 11), type held out, constant radius, column 3 |  | 7.54 | 7.54 | **6.88** | yes |
|  | I624 | S64 | , Pooled-seed study (Table 11), type held out, constant radius, column 4 |  | 3.85 | 3.85 | **4.02** | yes |
|  | I624 | S64 | , Pooled-seed study (Table 11), type held out, constant radius, column 5 |  | 2.88 | 2.88 | 2.88 | yes |
|  | I624 | S64 | , Pooled-seed study (Table 11), type held out, constant radius, column 6 |  | 72.06 | 72.06 | 72.06 | yes |
|  | I624 | S64 | , Pooled-seed study (Table 11), type held out, scaled radius, column 2 |  | 2.28 | 2.28 | **1.54** | yes |
|  | I624 | S64 | , Pooled-seed study (Table 11), type held out, scaled radius, column 3 |  | 4.13 | 4.13 | **3.68** | yes |
|  | I624 | S64 | , Pooled-seed study (Table 11), type held out, scaled radius, column 4 |  | 2.47 | 2.47 | **2.36** | yes |
|  | I624 | S64 | , Pooled-seed study (Table 11), type held out, scaled radius, column 5 |  | 2.88 | 2.88 | 2.88 | yes |
|  | I624 | S64 | , Pooled-seed study (Table 11), type held out, scaled radius, column 6 |  | 195.10 | 195.10 | 195.10 | yes |
|  | I624 | S64 | , Per-seed study (Table S42), random cells, column 2 |  | 7.29 | 7.38* | **6.97** | yes |
|  | I624 | S64 | , Per-seed study (Table S42), random cells, column 3 |  | 11.41 | 11.41 | **12.38** | yes |
|  | I624 | S64 | , Per-seed study (Table S42), random cells, column 4 |  | 7.66 | 7.73* | **7.73** | yes |
|  | I624 | S64 | , Per-seed study (Table S42), random cells, column 5 |  | 1.57 | 1.64* | **1.64** | yes |
|  | I624 | S64 | , Per-seed study (Table S42), random cells, column 6 |  | 32.13$^{\ddagger}$ | 32.13$^{\ddagger}$ | 32.13$^{\ddagger}$ | yes |
|  | I624 | S64 | , Per-seed study (Table S42), random cells, column 7 |  | 2.08$^{\ddagger}$ | 2.08$^{\ddagger}$ | 2.08$^{\ddagger}$ | yes |
|  | I624 | S64 | , Per-seed study (Table S42), type held out, column 2 |  | 5.50 | 5.34* | **5.63** | yes |
|  | I624 | S64 | , Per-seed study (Table S42), type held out, column 3 |  | 11.39 | 11.51* | **12.28** | yes |
|  | I624 | S64 | , Per-seed study (Table S42), type held out, column 4 |  | 9.23 | 9.32* | **10.34** | yes |

### supp/tab_n18.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 8 | I625 | S65 | Regret, random cells, six types Tent / Always adapt, column 3 |  | 6 | 6 | 6 | yes |
| 8 | I625 | S65 | Regret, random cells, six types Tent / Always adapt, column 4 |  | $+0.618$ | $+0.618$ | **$+0.611$** | yes |
| 8 | I625 | S65 | Regret, random cells, six types Tent / Always adapt, column 5 |  | [$+0.231$, $+0.954$] | [$+0.231$, $+0.954$] | **[$+0.219$, $+0.946$]** | yes |
| 8 | I625 | S65 | Regret, random cells, six types Tent / Always adapt, column 6 |  | [$+0.092$, $+1.145$] | [$+0.092$, $+1.145$] | **[$+0.079$, $+1.142$]** | yes |
| 8 | I625 | S65 | Regret, random cells, six types Tent / Always adapt, column 7 |  | $\bullet$ | $\bullet$ | $\bullet$ | yes |
| 9 | I625 | S65 | Regret, random cells, six types Tent / Always freeze, column 3 |  | 6 | 6 | 6 | yes |
| 9 | I625 | S65 | Regret, random cells, six types Tent / Always freeze, column 4 |  | $+12.214$ | $+12.214$ | **$+12.229$** | yes |
| 9 | I625 | S65 | Regret, random cells, six types Tent / Always freeze, column 5 |  | [$+6.304$, $+17.767$] | [$+6.304$, $+17.767$] | **[$+6.319$, $+17.773$]** | yes |
| 9 | I625 | S65 | Regret, random cells, six types Tent / Always freeze, column 6 |  | [$+3.902$, $+20.527$] | [$+3.902$, $+20.527$] | **[$+3.927$, $+20.530$]** | yes |
| 9 | I625 | S65 | Regret, random cells, six types Tent / Always freeze, column 7 |  | $\bullet$ | $\bullet$ | $\bullet$ | yes |
| 10 | I625 | S65 | Regret, random cells, six types Tent / Confidence gate, column 3 |  | 6 | 6 | 6 | yes |
| 10 | I625 | S65 | Regret, random cells, six types Tent / Confidence gate, column 4 |  | $+0.616$ | $+0.616$ | **$+0.611$** | yes |
| 10 | I625 | S65 | Regret, random cells, six types Tent / Confidence gate, column 5 |  | [$+0.253$, $+0.891$] | [$+0.253$, $+0.891$] | **[$+0.244$, $+0.884$]** | yes |
| 10 | I625 | S65 | Regret, random cells, six types Tent / Confidence gate, column 6 |  | [$+0.142$, $+1.091$] | [$+0.142$, $+1.091$] | **[$+0.132$, $+1.089$]** | yes |
| 10 | I625 | S65 | Regret, random cells, six types Tent / Confidence gate, column 7 |  | $\bullet$ | $\bullet$ | $\bullet$ | yes |
| 11 | I625 | S65 | Regret, random cells, six types Tent / Entropy gate, column 3 |  | 6 | 6 | 6 | yes |
| 11 | I625 | S65 | Regret, random cells, six types Tent / Entropy gate, column 4 |  | $+0.632$ | $+0.632$ | **$+0.625$** | yes |
| 11 | I625 | S65 | Regret, random cells, six types Tent / Entropy gate, column 5 |  | [$+0.273$, $+0.896$] | [$+0.273$, $+0.896$] | **[$+0.261$, $+0.891$]** | yes |
| 11 | I625 | S65 | Regret, random cells, six types Tent / Entropy gate, column 6 |  | [$+0.167$, $+1.097$] | [$+0.167$, $+1.097$] | **[$+0.154$, $+1.096$]** | yes |
| 11 | I625 | S65 | Regret, random cells, six types Tent / Entropy gate, column 7 |  | $\bullet$ | $\bullet$ | $\bullet$ | yes |
| 12 | I625 | S65 | Regret, random cells, six types Tent / Drift gate, column 3 |  | 6 | 6 | 6 | yes |
| 12 | I625 | S65 | Regret, random cells, six types Tent / Drift gate, column 4 |  | $+12.214$ | $+12.214$ | **$+12.229$** | yes |
| 12 | I625 | S65 | Regret, random cells, six types Tent / Drift gate, column 5 |  | [$+6.251$, $+17.767$] | [$+6.251$, $+17.767$] | **[$+6.274$, $+17.773$]** | yes |
| 12 | I625 | S65 | Regret, random cells, six types Tent / Drift gate, column 6 |  | [$+3.902$, $+20.527$] | [$+3.902$, $+20.527$] | **[$+3.927$, $+20.530$]** | yes |
| 12 | I625 | S65 | Regret, random cells, six types Tent / Drift gate, column 7 |  | $\bullet$ | $\bullet$ | $\bullet$ | yes |
| 13 | I625 | S65 | Regret, random cells, six types Tent / ATC-style gate, column 3 |  | 6 | 6 | 6 | yes |
| 13 | I625 | S65 | Regret, random cells, six types Tent / ATC-style gate, column 4 |  | $+0.171$ | $+0.171$ | **$+0.205$** | yes |
| 13 | I625 | S65 | Regret, random cells, six types Tent / ATC-style gate, column 5 |  | [$+0.011$, $+0.355$] | [$+0.011$, $+0.355$] | **[$+0.055$, $+0.396$]** | yes |
| 13 | I625 | S65 | Regret, random cells, six types Tent / ATC-style gate, column 6 |  | [$-0.079$, $+0.422$] | [$-0.079$, $+0.422$] | **[$-0.044$, $+0.453$]** | yes |
| 14 | I625 | S65 | Regret, random cells, six types Tent / Point rule, column 3 |  | 6 | 6 | 6 | yes |
| 14 | I625 | S65 | Regret, random cells, six types Tent / Point rule, column 4 |  | $-0.144$ | $-0.144$ | **$-0.143$** | yes |
| 14 | I625 | S65 | Regret, random cells, six types Tent / Point rule, column 5 |  | [$-0.314$, $-0.017$] | [$-0.314$, $-0.017$] | **[$-0.309$, $-0.013$]** | yes |
| 14 | I625 | S65 | Regret, random cells, six types Tent / Point rule, column 6 |  | [$-0.360$, $+0.073$] | [$-0.360$, $+0.073$] | **[$-0.359$, $+0.074$]** | yes |
| 15 | I625 | S65 | Regret, random cells, six types EATA / Always adapt, column 3 |  | 6 | 6 | 6 | yes |
| 15 | I625 | S65 | Regret, random cells, six types EATA / Always adapt, column 4 |  | $+0.167$ | $+0.167$ | **$+0.156$** | yes |
| 15 | I625 | S65 | Regret, random cells, six types EATA / Always adapt, column 5 |  | [$-0.127$, $+0.438$] | [$-0.127$, $+0.438$] | **[$-0.155$, $+0.435$]** | yes |
| 15 | I625 | S65 | Regret, random cells, six types EATA / Always adapt, column 6 |  | [$-0.243$, $+0.578$] | [$-0.243$, $+0.578$] | **[$-0.272$, $+0.583$]** | yes |
| 16 | I625 | S65 | Regret, random cells, six types EATA / Always freeze, column 3 |  | 6 | 6 | 6 | yes |
| 16 | I625 | S65 | Regret, random cells, six types EATA / Always freeze, column 4 |  | $+12.973$ | $+12.973$ | **$+12.967$** | yes |
| 16 | I625 | S65 | Regret, random cells, six types EATA / Always freeze, column 5 |  | [$+6.901$, $+18.748$] | [$+6.901$, $+18.748$] | **[$+6.879$, $+18.746$]** | yes |
| 16 | I625 | S65 | Regret, random cells, six types EATA / Always freeze, column 6 |  | [$+4.392$, $+21.555$] | [$+4.392$, $+21.555$] | **[$+4.375$, $+21.559$]** | yes |
| 16 | I625 | S65 | Regret, random cells, six types EATA / Always freeze, column 7 |  | $\bullet$ | $\bullet$ | $\bullet$ | yes |
| 17 | I625 | S65 | Regret, random cells, six types EATA / Confidence gate, column 3 |  | 6 | 6 | 6 | yes |
| 17 | I625 | S65 | Regret, random cells, six types EATA / Confidence gate, column 4 |  | $+0.109$ | $+0.109$ | **$+0.098$** | yes |
| 17 | I625 | S65 | Regret, random cells, six types EATA / Confidence gate, column 5 |  | [$-0.048$, $+0.241$] | [$-0.048$, $+0.241$] | **[$-0.075$, $+0.236$]** | yes |
| 17 | I625 | S65 | Regret, random cells, six types EATA / Confidence gate, column 6 |  | [$-0.102$, $+0.321$] | [$-0.102$, $+0.321$] | **[$-0.131$, $+0.327$]** | yes |
| 18 | I625 | S65 | Regret, random cells, six types EATA / Entropy gate, column 3 |  | 6 | 6 | 6 | yes |
| 18 | I625 | S65 | Regret, random cells, six types EATA / Entropy gate, column 4 |  | $+0.140$ | $+0.140$ | **$+0.130$** | yes |
| 18 | I625 | S65 | Regret, random cells, six types EATA / Entropy gate, column 5 |  | [$-0.004$, $+0.255$] | [$-0.004$, $+0.255$] | **[$-0.032$, $+0.255$]** | yes |
| 18 | I625 | S65 | Regret, random cells, six types EATA / Entropy gate, column 6 |  | [$-0.048$, $+0.328$] | [$-0.048$, $+0.328$] | **[$-0.078$, $+0.338$]** | yes |
| 19 | I625 | S65 | Regret, random cells, six types EATA / Drift gate, column 3 |  | 6 | 6 | 6 | yes |
| 19 | I625 | S65 | Regret, random cells, six types EATA / Drift gate, column 4 |  | $+12.973$ | $+12.973$ | **$+12.967$** | yes |
| 19 | I625 | S65 | Regret, random cells, six types EATA / Drift gate, column 5 |  | [$+6.898$, $+18.748$] | [$+6.898$, $+18.748$] | **[$+6.879$, $+18.746$]** | yes |
| 19 | I625 | S65 | Regret, random cells, six types EATA / Drift gate, column 6 |  | [$+4.392$, $+21.555$] | [$+4.392$, $+21.555$] | **[$+4.375$, $+21.559$]** | yes |
| 19 | I625 | S65 | Regret, random cells, six types EATA / Drift gate, column 7 |  | $\bullet$ | $\bullet$ | $\bullet$ | yes |
| 20 | I625 | S65 | Regret, random cells, six types EATA / ATC-style gate, column 3 |  | 6 | 6 | 6 | yes |
| 20 | I625 | S65 | Regret, random cells, six types EATA / ATC-style gate, column 4 |  | $+0.038$ | $+0.038$ | **$+0.036$** | yes |
| 20 | I625 | S65 | Regret, random cells, six types EATA / ATC-style gate, column 5 |  | [$-0.060$, $+0.107$] | [$-0.060$, $+0.107$] | **[$-0.073$, $+0.109$]** | yes |
| 20 | I625 | S65 | Regret, random cells, six types EATA / ATC-style gate, column 6 |  | [$-0.087$, $+0.163$] | [$-0.087$, $+0.163$] | **[$-0.102$, $+0.175$]** | yes |
| 21 | I625 | S65 | Regret, random cells, six types EATA / Point rule, column 3 |  | 6 | 6 | 6 | yes |
| 21 | I625 | S65 | Regret, random cells, six types EATA / Point rule, column 4 |  | $-0.133$ | $-0.133$ | **$-0.144$** | yes |
| 21 | I625 | S65 | Regret, random cells, six types EATA / Point rule, column 5 |  | [$-0.320$, $-0.016$] | [$-0.320$, $-0.016$] | **[$-0.345$, $-0.018$]** | yes |
| 21 | I625 | S65 | Regret, random cells, six types EATA / Point rule, column 6 |  | [$-0.368$, $+0.102$] | [$-0.368$, $+0.102$] | **[$-0.398$, $+0.110$]** | yes |
| 22 | I625 | S65 | Regret, random cells, six types SAR / Always adapt, column 3 |  | 6 | 6 | 6 | yes |
| 22 | I625 | S65 | Regret, random cells, six types SAR / Always adapt, column 4 |  | $-0.133$ | $-0.133$ | **$-0.131$** | yes |
| 22 | I625 | S65 | Regret, random cells, six types SAR / Always adapt, column 5 |  | [$-0.274$, $-0.016$] | [$-0.274$, $-0.016$] | **[$-0.272$, $-0.014$]** | yes |
| 22 | I625 | S65 | Regret, random cells, six types SAR / Always adapt, column 6 |  | [$-0.322$, $+0.057$] | [$-0.322$, $+0.057$] | **[$-0.321$, $+0.060$]** | yes |
| 23 | I625 | S65 | Regret, random cells, six types SAR / Always freeze, column 3 |  | 6 | 6 | 6 | yes |
| 23 | I625 | S65 | Regret, random cells, six types SAR / Always freeze, column 4 |  | $+13.881$ | $+13.881$ | **$+13.883$** | yes |
| 23 | I625 | S65 | Regret, random cells, six types SAR / Always freeze, column 5 |  | [$+8.003$, $+19.685$] | [$+8.003$, $+19.685$] | **[$+8.008$, $+19.687$]** | yes |
| 23 | I625 | S65 | Regret, random cells, six types SAR / Always freeze, column 6 |  | [$+5.340$, $+22.422$] | [$+5.340$, $+22.422$] | **[$+5.343$, $+22.424$]** | yes |
| 23 | I625 | S65 | Regret, random cells, six types SAR / Always freeze, column 7 |  | $\bullet$ | $\bullet$ | $\bullet$ | yes |
| 24 | I625 | S65 | Regret, random cells, six types SAR / Confidence gate, column 3 |  | 6 | 6 | 6 | yes |
| 24 | I625 | S65 | Regret, random cells, six types SAR / Confidence gate, column 4 |  | $+0.216$ | $+0.216$ | **$+0.218$** | yes |
| 24 | I625 | S65 | Regret, random cells, six types SAR / Confidence gate, column 5 |  | [$+0.008$, $+0.495$] | [$+0.008$, $+0.495$] | **[$+0.008$, $+0.501$]** | yes |
| 24 | I625 | S65 | Regret, random cells, six types SAR / Confidence gate, column 6 |  | [$-0.151$, $+0.583$] | [$-0.151$, $+0.583$] | **[$-0.152$, $+0.588$]** | yes |
| 25 | I625 | S65 | Regret, random cells, six types SAR / Entropy gate, column 3 |  | 6 | 6 | 6 | yes |
| 25 | I625 | S65 | Regret, random cells, six types SAR / Entropy gate, column 4 |  | $+0.405$ | $+0.405$ | **$+0.407$** | yes |
| 25 | I625 | S65 | Regret, random cells, six types SAR / Entropy gate, column 5 |  | [$+0.008$, $+0.821$] | [$+0.008$, $+0.821$] | **[$+0.008$, $+0.826$]** | yes |
| 25 | I625 | S65 | Regret, random cells, six types SAR / Entropy gate, column 6 |  | [$-0.235$, $+1.046$] | [$-0.235$, $+1.046$] | **[$-0.236$, $+1.050$]** | yes |
| 26 | I625 | S65 | Regret, random cells, six types SAR / Drift gate, column 3 |  | 6 | 6 | 6 | yes |
| 26 | I625 | S65 | Regret, random cells, six types SAR / Drift gate, column 4 |  | $+10.393$ | $+10.393$ | **$+10.395$** | yes |
| 26 | I625 | S65 | Regret, random cells, six types SAR / Drift gate, column 5 |  | [$+2.977$, $+18.385$] | [$+2.977$, $+18.385$] | **[$+2.978$, $+18.384$]** | yes |
| 26 | I625 | S65 | Regret, random cells, six types SAR / Drift gate, column 6 |  | [$-1.062$, $+21.848$] | [$-1.062$, $+21.848$] | **[$-1.060$, $+21.850$]** | yes |
| 27 | I625 | S65 | Regret, random cells, six types SAR / ATC-style gate, column 3 |  | 6 | 6 | 6 | yes |
| 27 | I625 | S65 | Regret, random cells, six types SAR / ATC-style gate, column 4 |  | $+0.715$ | $+0.715$ | **$+0.705$** | yes |
| 27 | I625 | S65 | Regret, random cells, six types SAR / ATC-style gate, column 5 |  | [$+0.008$, $+1.484$] | [$+0.008$, $+1.484$] | **[$+0.008$, $+1.474$]** | yes |
| 27 | I625 | S65 | Regret, random cells, six types SAR / ATC-style gate, column 6 |  | [$-0.435$, $+1.864$] | [$-0.435$, $+1.864$] | **[$-0.430$, $+1.841$]** | yes |
| 28 | I625 | S65 | Regret, random cells, six types SAR / Point rule, column 3 |  | 6 | 6 | 6 | yes |
| 28 | I625 | S65 | Regret, random cells, six types SAR / Point rule, column 4 |  | $-0.137$ | $-0.137$ | **$-0.135$** | yes |
| 28 | I625 | S65 | Regret, random cells, six types SAR / Point rule, column 5 |  | [$-0.278$, $-0.020$] | [$-0.278$, $-0.020$] | **[$-0.275$, $-0.019$]** | yes |
| 28 | I625 | S65 | Regret, random cells, six types SAR / Point rule, column 6 |  | [$-0.324$, $+0.049$] | [$-0.324$, $+0.049$] | **[$-0.322$, $+0.052$]** | yes |
| 31 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid Tent / Always adapt, column 3 |  | 6 | 6 | 6 | yes |
| 31 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid Tent / Always adapt, column 4 |  | $+0.221$ | $+0.221$ | **$+0.124$** | yes |
| 31 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid Tent / Always adapt, column 5 |  | [$-0.742$, $+0.945$] | [$-0.742$, $+0.945$] | **[$-0.798$, $+0.822$]** | yes |
| 31 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid Tent / Always adapt, column 6 |  | [$-1.033$, $+1.476$] | [$-1.033$, $+1.476$] | **[$-1.082$, $+1.331$]** | yes |
| 32 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid Tent / Always freeze, column 3 |  | 6 | 6 | 6 | yes |
| 32 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid Tent / Always freeze, column 4 |  | $+11.818$ | $+11.818$ | **$+11.742$** | yes |
| 32 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid Tent / Always freeze, column 5 |  | [$+6.001$, $+17.424$] | [$+6.001$, $+17.424$] | **[$+5.924$, $+17.360$]** | yes |
| 32 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid Tent / Always freeze, column 6 |  | [$+3.527$, $+20.109$] | [$+3.527$, $+20.109$] | **[$+3.377$, $+20.107$]** | yes |
| 32 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid Tent / Always freeze, column 7 |  | $\bullet$ | $\bullet$ | $\bullet$ | yes |
| 33 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid Tent / ATC-style gate, column 3 |  | 6 | 6 | 6 | yes |
| 33 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid Tent / ATC-style gate, column 4 |  | $-0.226$ | $-0.226$ | **$-0.282$** | yes |
| 33 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid Tent / ATC-style gate, column 5 |  | [$-0.919$, $+0.199$] | [$-0.919$, $+0.199$] | **[$-0.934$, $+0.170$]** | yes |
| 33 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid Tent / ATC-style gate, column 6 |  | [$-1.111$, $+0.660$] | [$-1.111$, $+0.660$] | **[$-1.102$, $+0.538$]** | yes |
| 34 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid EATA / Always adapt, column 3 |  | 6 | 6 | 6 | yes |
| 34 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid EATA / Always adapt, column 4 |  | $-0.526$ | $-0.526$ | **$-0.467$** | yes |
| 34 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid EATA / Always adapt, column 5 |  | [$-1.447$, $+0.284$] | [$-1.447$, $+0.284$] | **[$-1.429$, $+0.348$]** | yes |
| 34 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid EATA / Always adapt, column 6 |  | [$-1.811$, $+0.758$] | [$-1.811$, $+0.758$] | **[$-1.790$, $+0.857$]** | yes |
| 35 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid EATA / Always freeze, column 3 |  | 6 | 6 | 6 | yes |
| 35 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid EATA / Always freeze, column 4 |  | $+12.280$ | $+12.280$ | **$+12.345$** | yes |
| 35 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid EATA / Always freeze, column 5 |  | [$+6.177$, $+18.161$] | [$+6.177$, $+18.161$] | **[$+6.242$, $+18.179$]** | yes |
| 35 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid EATA / Always freeze, column 6 |  | [$+3.569$, $+20.990$] | [$+3.569$, $+20.990$] | **[$+3.694$, $+20.996$]** | yes |
| 35 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid EATA / Always freeze, column 7 |  | $\bullet$ | $\bullet$ | $\bullet$ | yes |
| 36 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid EATA / ATC-style gate, column 3 |  | 6 | 6 | 6 | yes |
| 36 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid EATA / ATC-style gate, column 4 |  | $-0.656$ | $-0.656$ | **$-0.586$** | yes |
| 36 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid EATA / ATC-style gate, column 5 |  | [$-1.423$, $-0.012$] | [$-1.423$, $-0.012$] | **[$-1.398$, $+0.054$]** | yes |
| 36 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid EATA / ATC-style gate, column 6 |  | [$-1.701$, $+0.390$] | [$-1.701$, $+0.390$] | **[$-1.655$, $+0.483$]** | yes |
| 37 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid SAR / Always adapt, column 3 |  | 6 | 6 | 6 | yes |
| 37 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid SAR / Always adapt, column 4 |  | $-1.312$ | $-1.312$ | **$-1.186$** | yes |
| 37 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid SAR / Always adapt, column 5 |  | [$-2.215$, $-0.443$] | [$-2.215$, $-0.443$] | **[$-2.092$, $-0.323$]** | yes |
| 37 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid SAR / Always adapt, column 6 |  | [$-2.621$, $-0.002$] | [$-2.621$, $-0.002$] | **[$-2.545$, $+0.174$]** | yes |
| 37 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid SAR / Always adapt, column 7 |  | $\bullet$ | $\bullet$ | **** | yes |
| 38 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid SAR / Always freeze, column 3 |  | 6 | 6 | 6 | yes |
| 38 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid SAR / Always freeze, column 4 |  | $+12.702$ | $+12.702$ | **$+12.828$** | yes |
| 38 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid SAR / Always freeze, column 5 |  | [$+6.370$, $+18.848$] | [$+6.370$, $+18.848$] | **[$+6.496$, $+18.865$]** | yes |
| 38 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid SAR / Always freeze, column 6 |  | [$+3.590$, $+21.814$] | [$+3.590$, $+21.814$] | **[$+3.829$, $+21.827$]** | yes |
| 38 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid SAR / Always freeze, column 7 |  | $\bullet$ | $\bullet$ | $\bullet$ | yes |
| 39 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid SAR / ATC-style gate, column 3 |  | 6 | 6 | 6 | yes |
| 39 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid SAR / ATC-style gate, column 4 |  | $-0.464$ | $-0.464$ | **$-0.350$** | yes |
| 39 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid SAR / ATC-style gate, column 5 |  | [$-0.836$, $-0.134$] | [$-0.836$, $-0.134$] | **[$-0.584$, $-0.116$]** | yes |
| 39 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid SAR / ATC-style gate, column 6 |  | [$-0.971$, $+0.043$] | [$-0.971$, $+0.043$] | **[$-0.691$, $-0.009$]** | yes |
| 39 | I625 | S65 | Regret, corruption type held out, radius from held-out types, six-type grid SAR / ATC-style gate, column 7 |  |  |  | **$\bullet$** | yes |
| 42 | I625 | S65 | The same, 15-type grid Tent / Always adapt, column 3 |  | 15 | 15 | 15 | yes |
| 42 | I625 | S65 | The same, 15-type grid Tent / Always adapt, column 4 |  | $+0.886$ | $+0.886$ | **$+0.745$** | yes |
| 42 | I625 | S65 | The same, 15-type grid Tent / Always adapt, column 5 |  | [$+0.398$, $+1.415$] | [$+0.398$, $+1.415$] | **[$+0.280$, $+1.243$]** | yes |
| 42 | I625 | S65 | The same, 15-type grid Tent / Always adapt, column 6 |  | [$+0.306$, $+1.467$] | [$+0.306$, $+1.467$] | **[$+0.195$, $+1.295$]** | yes |
| 42 | I625 | S65 | The same, 15-type grid Tent / Always adapt, column 7 |  | $\bullet$ | $\bullet$ | $\bullet$ | yes |
| 43 | I625 | S65 | The same, 15-type grid Tent / Always freeze, column 3 |  | 15 | 15 | 15 | yes |
| 43 | I625 | S65 | The same, 15-type grid Tent / Always freeze, column 4 |  | $+8.137$ | $+8.137$ | **$+8.342$** | yes |
| 43 | I625 | S65 | The same, 15-type grid Tent / Always freeze, column 5 |  | [$+5.203$, $+11.067$] | [$+5.203$, $+11.067$] | **[$+5.354$, $+11.323$]** | yes |
| 43 | I625 | S65 | The same, 15-type grid Tent / Always freeze, column 6 |  | [$+4.814$, $+11.460$] | [$+4.814$, $+11.460$] | **[$+4.959$, $+11.725$]** | yes |
| 43 | I625 | S65 | The same, 15-type grid Tent / Always freeze, column 7 |  | $\bullet$ | $\bullet$ | $\bullet$ | yes |
| 44 | I625 | S65 | The same, 15-type grid Tent / ATC-style gate, column 3 |  | 15 | 15 | 15 | yes |
| 44 | I625 | S65 | The same, 15-type grid Tent / ATC-style gate, column 4 |  | $+0.882$ | $+0.882$ | **$+0.740$** | yes |
| 44 | I625 | S65 | The same, 15-type grid Tent / ATC-style gate, column 5 |  | [$+0.398$, $+1.404$] | [$+0.398$, $+1.404$] | **[$+0.280$, $+1.230$]** | yes |
| 44 | I625 | S65 | The same, 15-type grid Tent / ATC-style gate, column 6 |  | [$+0.307$, $+1.457$] | [$+0.307$, $+1.457$] | **[$+0.196$, $+1.283$]** | yes |
| 44 | I625 | S65 | The same, 15-type grid Tent / ATC-style gate, column 7 |  | $\bullet$ | $\bullet$ | $\bullet$ | yes |
| 45 | I625 | S65 | The same, 15-type grid EATA / Always adapt, column 3 |  | 15 | 15 | 15 | yes |
| 45 | I625 | S65 | The same, 15-type grid EATA / Always adapt, column 4 |  | $-0.209$ | $-0.209$ | **$-0.229$** | yes |
| 45 | I625 | S65 | The same, 15-type grid EATA / Always adapt, column 5 |  | [$-0.463$, $+0.039$] | [$-0.463$, $+0.039$] | **[$-0.493$, $+0.028$]** | yes |
| 45 | I625 | S65 | The same, 15-type grid EATA / Always adapt, column 6 |  | [$-0.492$, $+0.075$] | [$-0.492$, $+0.075$] | **[$-0.523$, $+0.065$]** | yes |
| 46 | I625 | S65 | The same, 15-type grid EATA / Always freeze, column 3 |  | 15 | 15 | 15 | yes |
| 46 | I625 | S65 | The same, 15-type grid EATA / Always freeze, column 4 |  | $+9.957$ | $+9.957$ | **$+9.953$** | yes |
| 46 | I625 | S65 | The same, 15-type grid EATA / Always freeze, column 5 |  | [$+6.640$, $+13.190$] | [$+6.640$, $+13.190$] | **[$+6.632$, $+13.186$]** | yes |
| 46 | I625 | S65 | The same, 15-type grid EATA / Always freeze, column 6 |  | [$+6.231$, $+13.684$] | [$+6.231$, $+13.684$] | **[$+6.224$, $+13.682$]** | yes |
| 46 | I625 | S65 | The same, 15-type grid EATA / Always freeze, column 7 |  | $\bullet$ | $\bullet$ | $\bullet$ | yes |
| 47 | I625 | S65 | The same, 15-type grid EATA / ATC-style gate, column 3 |  | 15 | 15 | 15 | yes |
| 47 | I625 | S65 | The same, 15-type grid EATA / ATC-style gate, column 4 |  | $-0.352$ | $-0.352$ | **$-0.371$** | yes |
| 47 | I625 | S65 | The same, 15-type grid EATA / ATC-style gate, column 5 |  | [$-0.547$, $-0.161$] | [$-0.547$, $-0.161$] | **[$-0.578$, $-0.164$]** | yes |
| 47 | I625 | S65 | The same, 15-type grid EATA / ATC-style gate, column 6 |  | [$-0.571$, $-0.134$] | [$-0.571$, $-0.134$] | **[$-0.604$, $-0.137$]** | yes |
| 47 | I625 | S65 | The same, 15-type grid EATA / ATC-style gate, column 7 |  | $\bullet$ | $\bullet$ | $\bullet$ | yes |
| 48 | I625 | S65 | The same, 15-type grid SAR / Always adapt, column 3 |  | 15 | 15 | 15 | yes |
| 48 | I625 | S65 | The same, 15-type grid SAR / Always adapt, column 4 |  | $+19.081$ | $+19.081$ | **$-0.832$** | yes |
| 48 | I625 | S65 | The same, 15-type grid SAR / Always adapt, column 5 |  | [$+15.672$, $+22.342$] | [$+15.672$, $+22.342$] | **[$-1.156$, $-0.513$]** | yes |
| 48 | I625 | S65 | The same, 15-type grid SAR / Always adapt, column 6 |  | [$+15.288$, $+22.874$] | [$+15.288$, $+22.874$] | **[$-1.198$, $-0.467$]** | yes |
| 48 | I625 | S65 | The same, 15-type grid SAR / Always adapt, column 7 |  | $\bullet$ | $\bullet$ | $\bullet$ | yes |
| 49 | I625 | S65 | The same, 15-type grid SAR / Always freeze, column 3 |  | 15 | 15 | 15 | yes |
| 49 | I625 | S65 | The same, 15-type grid SAR / Always freeze, column 4 |  | $+0.686$ | $+0.686$ | **$+11.548$** | yes |
| 49 | I625 | S65 | The same, 15-type grid SAR / Always freeze, column 5 |  | [$+0.068$, $+1.631$] | [$+0.068$, $+1.631$] | **[$+7.975$, $+14.983$]** | yes |
| 49 | I625 | S65 | The same, 15-type grid SAR / Always freeze, column 6 |  | [$-0.224$, $+1.596$] | [$-0.224$, $+1.596$] | **[$+7.585$, $+15.512$]** | yes |
| 49 | I625 | S65 | The same, 15-type grid SAR / Always freeze, column 7 |  |  |  | **$\bullet$** | yes |
| 50 | I625 | S65 | The same, 15-type grid SAR / ATC-style gate, column 3 |  | 15 | 15 | 15 | yes |
| 50 | I625 | S65 | The same, 15-type grid SAR / ATC-style gate, column 4 |  | $+0.259$ | $+0.259$ | **$+0.796$** | yes |
| 50 | I625 | S65 | The same, 15-type grid SAR / ATC-style gate, column 5 |  | [$-0.006$, $+0.660$] | [$-0.006$, $+0.660$] | **[$-0.633$, $+2.771$]** | yes |
| 50 | I625 | S65 | The same, 15-type grid SAR / ATC-style gate, column 6 |  | [$-0.144$, $+0.663$] | [$-0.144$, $+0.663$] | **[$-1.183$, $+2.775$]** | yes |
| 53 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius Tent / Point rule, weight 5, column 2 |  | Point rule, weight 5 | Point rule, weight 5 | Point rule, weight 5 | yes |
| 53 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius Tent / Point rule, weight 5, column 3 |  | 6 | 6 | 6 | yes |
| 53 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius Tent / Point rule, weight 5, column 4 |  | $+0.144$ | $+0.144$ | **$+0.170$** | yes |
| 53 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius Tent / Point rule, weight 5, column 5 |  | [$-0.129$, $+0.457$] | [$-0.129$, $+0.457$] | **[$-0.040$, $+0.424$]** | yes |
| 53 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius Tent / Point rule, weight 5, column 6 |  | [$-0.283$, $+0.570$] | [$-0.283$, $+0.570$] | **[$-0.170$, $+0.510$]** | yes |
| 54 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius Tent / Point rule, weight 20, column 2 |  | Point rule, weight 20 | Point rule, weight 20 | Point rule, weight 20 | yes |
| 54 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius Tent / Point rule, weight 20, column 3 |  | 6 | 6 | 6 | yes |
| 54 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius Tent / Point rule, weight 20, column 4 |  | $+0.936$ | $+0.936$ | **$+0.905$** | yes |
| 54 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius Tent / Point rule, weight 20, column 5 |  | [$+0.082$, $+2.105$] | [$+0.082$, $+2.105$] | **[$+0.157$, $+1.913$]** | yes |
| 54 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius Tent / Point rule, weight 20, column 6 |  | [$-0.582$, $+2.455$] | [$-0.582$, $+2.455$] | **[$-0.418$, $+2.228$]** | yes |
| 55 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius EATA / Point rule, weight 5, column 2 |  | Point rule, weight 5 | Point rule, weight 5 | Point rule, weight 5 | yes |
| 55 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius EATA / Point rule, weight 5, column 3 |  | 6 | 6 | 6 | yes |
| 55 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius EATA / Point rule, weight 5, column 4 |  | $+0.016$ | $+0.016$ | **$+0.026$** | yes |
| 55 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius EATA / Point rule, weight 5, column 5 |  | [$-0.055$, $+0.116$] | [$-0.055$, $+0.116$] | **[$-0.026$, $+0.103$]** | yes |
| 55 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius EATA / Point rule, weight 5, column 6 |  | [$-0.108$, $+0.141$] | [$-0.108$, $+0.141$] | **[$-0.071$, $+0.123$]** | yes |
| 56 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius EATA / Point rule, weight 20, column 2 |  | Point rule, weight 20 | Point rule, weight 20 | Point rule, weight 20 | yes |
| 56 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius EATA / Point rule, weight 20, column 3 |  | 6 | 6 | 6 | yes |
| 56 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius EATA / Point rule, weight 20, column 4 |  | $+0.298$ | $+0.298$ | **$+0.321$** | yes |
| 56 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius EATA / Point rule, weight 20, column 5 |  | [$+0.089$, $+0.606$] | [$+0.089$, $+0.606$] | **[$+0.123$, $+0.556$]** | yes |
| 56 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius EATA / Point rule, weight 20, column 6 |  | [$-0.085$, $+0.681$] | [$-0.085$, $+0.681$] | **[$+0.001$, $+0.640$]** | yes |
| 56 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius EATA / Point rule, weight 20, column 7 |  |  |  | **$\bullet$** | yes |
| 57 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius SAR / Point rule, weight 5, column 2 |  | Point rule, weight 5 | Point rule, weight 5 | Point rule, weight 5 | yes |
| 57 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius SAR / Point rule, weight 5, column 3 |  | 6 | 6 | 6 | yes |
| 57 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius SAR / Point rule, weight 5, column 4 |  | $+0.083$ | $+0.083$ | **$+0.086$** | yes |
| 57 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius SAR / Point rule, weight 5, column 5 |  | [$-0.065$, $+0.232$] | [$-0.065$, $+0.232$] | **[$-0.059$, $+0.234$]** | yes |
| 57 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius SAR / Point rule, weight 5, column 6 |  | [$-0.139$, $+0.306$] | [$-0.139$, $+0.306$] | **[$-0.133$, $+0.306$]** | yes |
| 58 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius SAR / Point rule, weight 20, column 2 |  | Point rule, weight 20 | Point rule, weight 20 | Point rule, weight 20 | yes |
| 58 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius SAR / Point rule, weight 20, column 3 |  | 6 | 6 | 6 | yes |
| 58 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius SAR / Point rule, weight 20, column 4 |  | $+0.577$ | $+0.577$ | **$+0.578$** | yes |
| 58 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius SAR / Point rule, weight 20, column 5 |  | [$+0.026$, $+1.141$] | [$+0.026$, $+1.141$] | **[$+0.028$, $+1.142$]** | yes |
| 58 | I625 | S65 | Weighted loss, corruption type held out, six types, KGA with the scaled radius SAR / Point rule, weight 20, column 6 |  | [$-0.290$, $+1.443$] | [$-0.290$, $+1.443$] | **[$-0.288$, $+1.445$]** | yes |

### supp/tab_n19.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 11 | I626 | S66 | Tent Point rule, column 2 |  | 102 (4.72) | 102 (4.72) | **117 (5.42)** | yes |
| 11 | I626 | S66 | Tent Point rule, column 3 |  | 11.9 (JPEG) | 11.9 (JPEG) | **13.3 (JPEG)** | yes |
| 11 | I626 | S66 | Tent Point rule, column 4 |  | 0.049 | 0.049 | **0.051** | yes |
| 11 | I626 | S66 | Tent Point rule, column 5 |  | 42 (3.11) | 42 (3.11) | **52 (3.85)** | yes |
| 11 | I626 | S66 | Tent Point rule, column 6 |  | 16.7 (JPEG) | 16.7 (JPEG) | **21.1 (JPEG)** | yes |
| 11 | I626 | S66 | Tent Point rule, column 7 |  | 0.065 | 0.065 | **0.064** | yes |
| 12 | I626 | S66 | Tent KGA, usual radius, column 2 |  | 3 (0.14) | 3 (0.14) | **4 (0.19)** | yes |
| 12 | I626 | S66 | Tent KGA, usual radius, column 3 |  | 0.8 (JPEG) | 0.8 (JPEG) | **1.1 (JPEG)** | yes |
| 12 | I626 | S66 | Tent KGA, usual radius, column 4 |  | 0.213 | 0.213 | **0.222** | yes |
| 12 | I626 | S66 | Tent KGA, usual radius, column 5 |  | 0 (0.00) | 0 (0.00) | 0 (0.00) | yes |
| 12 | I626 | S66 | Tent KGA, usual radius, column 6 |  | none | none | none | yes |
| 12 | I626 | S66 | Tent KGA, usual radius, column 7 |  | 0.206 | 0.206 | **0.218** | yes |
| 13 | I626 | S66 | Tent KGA, held-out-type radius, column 2 |  | 0 (0.00) | 0 (0.00) | 0 (0.00) | yes |
| 13 | I626 | S66 | Tent KGA, held-out-type radius, column 3 |  | none | none | none | yes |
| 13 | I626 | S66 | Tent KGA, held-out-type radius, column 4 |  | 0.576 | 0.576 | **0.667** | yes |
| 13 | I626 | S66 | Tent KGA, held-out-type radius, column 5 |  | 0 (0.00) | 0 (0.00) | 0 (0.00) | yes |
| 13 | I626 | S66 | Tent KGA, held-out-type radius, column 6 |  | none | none | none | yes |
| 13 | I626 | S66 | Tent KGA, held-out-type radius, column 7 |  | 0.249 | 0.249 | **0.279** | yes |
| 14 | I626 | S66 | Tent Always adapt, column 2 |  | 721 (33.38) | 721 (33.38) | **719 (33.29)** | yes |
| 14 | I626 | S66 | Tent Always adapt, column 3 |  | 46.4 (fog) | 46.4 (fog) | 46.4 (fog) | yes |
| 14 | I626 | S66 | Tent Always adapt, column 4 |  | 0.798 | 0.798 | **0.792** | yes |
| 14 | I626 | S66 | Tent Always adapt, column 5 |  | 505 (37.41) | 505 (37.41) | **497 (36.81)** | yes |
| 14 | I626 | S66 | Tent Always adapt, column 6 |  | 92.2 (JPEG) | 92.2 (JPEG) | 92.2 (JPEG) | yes |
| 14 | I626 | S66 | Tent Always adapt, column 7 |  | 1.135 | 1.135 | **1.023** | yes |
| 15 | I626 | S66 | Tent ATC-style gate, column 2 |  | 240 (11.11) | 240 (11.11) | **238 (11.02)** | yes |
| 15 | I626 | S66 | Tent ATC-style gate, column 3 |  | 39.4 (JPEG) | 39.4 (JPEG) | **40.3 (JPEG)** | yes |
| 15 | I626 | S66 | Tent ATC-style gate, column 4 |  | 0.350 | 0.350 | **0.385** | yes |
| 15 | I626 | S66 | Tent ATC-style gate, column 5 |  | 504 (37.33) | 504 (37.33) | **496 (36.74)** | yes |
| 15 | I626 | S66 | Tent ATC-style gate, column 6 |  | 92.2 (JPEG) | 92.2 (JPEG) | 92.2 (JPEG) | yes |
| 15 | I626 | S66 | Tent ATC-style gate, column 7 |  | 1.131 | 1.131 | **1.018** | yes |
| 18 | I626 | S66 | EATA Point rule, column 2 |  | 64 (2.96) | 64 (2.96) | **69 (3.19)** | yes |
| 18 | I626 | S66 | EATA Point rule, column 3 |  | 6.1 (pixelate) | 6.1 (pixelate) | **6.7 (pixelate)** | yes |
| 18 | I626 | S66 | EATA Point rule, column 4 |  | 0.025 | 0.025 | **0.028** | yes |
| 18 | I626 | S66 | EATA Point rule, column 5 |  | 38 (2.81) | 38 (2.81) | **35 (2.59)** | yes |
| 18 | I626 | S66 | EATA Point rule, column 6 |  | 12.2 (JPEG) | 12.2 (JPEG) | **8.9 (JPEG)** | yes |
| 18 | I626 | S66 | EATA Point rule, column 7 |  | 0.029 | 0.029 | **0.027** | yes |
| 19 | I626 | S66 | EATA KGA, usual radius, column 2 |  | 1 (0.05) | 1 (0.05) | 1 (0.05) | yes |
| 19 | I626 | S66 | EATA KGA, usual radius, column 3 |  | 0.3 (JPEG) | 0.3 (JPEG) | 0.3 (JPEG) | yes |
| 19 | I626 | S66 | EATA KGA, usual radius, column 4 |  | 0.171 | 0.171 | 0.171 | yes |
| 19 | I626 | S66 | EATA KGA, usual radius, column 5 |  | 0 (0.00) | 0 (0.00) | **3 (0.22)** | yes |
| 19 | I626 | S66 | EATA KGA, usual radius, column 6 |  | none | none | **2.2 (JPEG)** | yes |
| 19 | I626 | S66 | EATA KGA, usual radius, column 7 |  | 0.265 | 0.265 | **0.315** | yes |
| 20 | I626 | S66 | EATA KGA, held-out-type radius, column 2 |  | 0 (0.00) | 0 (0.00) | 0 (0.00) | yes |
| 20 | I626 | S66 | EATA KGA, held-out-type radius, column 3 |  | none | none | none | yes |
| 20 | I626 | S66 | EATA KGA, held-out-type radius, column 4 |  | 0.854 | 0.854 | **0.793** | yes |
| 20 | I626 | S66 | EATA KGA, held-out-type radius, column 5 |  | 0 (0.00) | 0 (0.00) | 0 (0.00) | yes |
| 20 | I626 | S66 | EATA KGA, held-out-type radius, column 6 |  | none | none | none | yes |
| 20 | I626 | S66 | EATA KGA, held-out-type radius, column 7 |  | 0.499 | 0.499 | **0.512** | yes |
| 21 | I626 | S66 | EATA Always adapt, column 2 |  | 559 (25.88) | 559 (25.88) | **556 (25.74)** | yes |
| 21 | I626 | S66 | EATA Always adapt, column 3 |  | 44.2 (defocus blur, fog) | 44.2 (defocus blur, fog) | **44.4 (fog)** | yes |
| 21 | I626 | S66 | EATA Always adapt, column 4 |  | 0.328 | 0.328 | **0.326** | yes |
| 21 | I626 | S66 | EATA Always adapt, column 5 |  | 260 (19.26) | 260 (19.26) | **261 (19.33)** | yes |
| 21 | I626 | S66 | EATA Always adapt, column 6 |  | 63.3 (brightness) | 63.3 (brightness) | **62.2 (brightness)** | yes |
| 21 | I626 | S66 | EATA Always adapt, column 7 |  | 0.291 | 0.291 | **0.283** | yes |
| 22 | I626 | S66 | EATA ATC-style gate, column 2 |  | 113 (5.23) | 113 (5.23) | **121 (5.60)** | yes |
| 22 | I626 | S66 | EATA ATC-style gate, column 3 |  | 10.3 (JPEG, pixelate) | 10.3 (JPEG, pixelate) | **10.8 (JPEG, pixelate)** | yes |
| 22 | I626 | S66 | EATA ATC-style gate, column 4 |  | 0.198 | 0.198 | **0.207** | yes |
| 22 | I626 | S66 | EATA ATC-style gate, column 5 |  | 164 (12.15) | 164 (12.15) | **163 (12.07)** | yes |
| 22 | I626 | S66 | EATA ATC-style gate, column 6 |  | 30.0 (brightness) | 30.0 (brightness) | **27.8 (JPEG)** | yes |
| 22 | I626 | S66 | EATA ATC-style gate, column 7 |  | 0.147 | 0.147 | **0.141** | yes |
| 25 | I626 | S66 | SAR Point rule, column 2 |  | 137 (6.34) | 137 (6.34) | **147 (6.81)** | yes |
| 25 | I626 | S66 | SAR Point rule, column 3 |  | 17.8 (fog) | 17.8 (fog) | **18.9 (fog)** | yes |
| 25 | I626 | S66 | SAR Point rule, column 4 |  | 0.031 | 0.031 | **0.033** | yes |
| 25 | I626 | S66 | SAR Point rule, column 5 |  | 11 (0.81) | 11 (0.81) | **48 (3.56)** | yes |
| 25 | I626 | S66 | SAR Point rule, column 6 |  | 5.6 (glass blur) | 5.6 (glass blur) | **18.9 (fog)** | yes |
| 25 | I626 | S66 | SAR Point rule, column 7 |  | 0.049 | 0.049 | **0.016** | yes |
| 26 | I626 | S66 | SAR KGA, usual radius, column 2 |  | 0 (0.00) | 0 (0.00) | 0 (0.00) | yes |
| 26 | I626 | S66 | SAR KGA, usual radius, column 3 |  | none | none | none | yes |
| 26 | I626 | S66 | SAR KGA, usual radius, column 4 |  | 0.160 | 0.160 | **0.162** | yes |
| 26 | I626 | S66 | SAR KGA, usual radius, column 5 |  | 1 (0.07) | 1 (0.07) | **0 (0.00)** | yes |
| 26 | I626 | S66 | SAR KGA, usual radius, column 6 |  | 1.1 (shot noise) | 1.1 (shot noise) | **none** | yes |
| 26 | I626 | S66 | SAR KGA, usual radius, column 7 |  | 0.217 | 0.217 | **0.266** | yes |
| 27 | I626 | S66 | SAR KGA, held-out-type radius, column 2 |  | 0 (0.00) | 0 (0.00) | 0 (0.00) | yes |
| 27 | I626 | S66 | SAR KGA, held-out-type radius, column 3 |  | none | none | none | yes |
| 27 | I626 | S66 | SAR KGA, held-out-type radius, column 4 |  | 1.345 | 1.345 | **1.219** | yes |
| 27 | I626 | S66 | SAR KGA, held-out-type radius, column 5 |  | 0 (0.00) | 0 (0.00) | 0 (0.00) | yes |
| 27 | I626 | S66 | SAR KGA, held-out-type radius, column 6 |  | none | none | none | yes |
| 27 | I626 | S66 | SAR KGA, held-out-type radius, column 7 |  | 0.269 | 0.269 | **0.850** | yes |
| 28 | I626 | S66 | SAR Always adapt, column 2 |  | 224 (10.37) | 224 (10.37) | 224 (10.37) | yes |
| 28 | I626 | S66 | SAR Always adapt, column 3 |  | 27.5 (fog) | 27.5 (fog) | 27.5 (fog) | yes |
| 28 | I626 | S66 | SAR Always adapt, column 4 |  | 0.034 | 0.034 | 0.034 | yes |
| 28 | I626 | S66 | SAR Always adapt, column 5 |  | 1,206 (89.33) | 1,206 (89.33) | **64 (4.74)** | yes |
| 28 | I626 | S66 | SAR Always adapt, column 6 |  | 100.0 (3 types$^{\dagger}$) | 100.0 (3 types$^{\dagger}$) | **23.3 (brightness)** | yes |
| 28 | I626 | S66 | SAR Always adapt, column 7 |  | 19.350 | 19.350 | **0.018** | yes |
| 29 | I626 | S66 | SAR ATC-style gate, column 2 |  | 0 (0.00) | 0 (0.00) | 0 (0.00) | yes |
| 29 | I626 | S66 | SAR ATC-style gate, column 3 |  | none | none | none | yes |
| 29 | I626 | S66 | SAR ATC-style gate, column 4 |  | 0.881 | 0.881 | **0.869** | yes |
| 29 | I626 | S66 | SAR ATC-style gate, column 5 |  | 1 (0.07) | 1 (0.07) | **0 (0.00)** | yes |
| 29 | I626 | S66 | SAR ATC-style gate, column 6 |  | 1.1 (contrast) | 1.1 (contrast) | **none** | yes |
| 29 | I626 | S66 | SAR ATC-style gate, column 7 |  | 0.529 | 0.529 | **1.646** | yes |
| 40 | I626 | S66 | Tent, column 2 |  | 170 (7.87) | 170 (7.87) | **183 (8.47)** | yes |
| 40 | I626 | S66 | Tent, column 3 |  | 12.5 (JPEG) | 12.5 (JPEG) | **14.4 (JPEG)** | yes |
| 40 | I626 | S66 | Tent, column 4 |  | 91 (6.74) | 91 (6.74) | **90 (6.67)** | yes |
| 40 | I626 | S66 | Tent, column 5 |  | 17.8 (JPEG) | 17.8 (JPEG) | **23.3 (JPEG)** | yes |
| 41 | I626 | S66 | EATA, column 2 |  | 145 (6.71) | 145 (6.71) | **158 (7.31)** | yes |
| 41 | I626 | S66 | EATA, column 3 |  | 10.3 (contrast) | 10.3 (contrast) | **12.2 (contrast)** | yes |
| 41 | I626 | S66 | EATA, column 4 |  | 64 (4.74) | 64 (4.74) | **62 (4.59)** | yes |
| 41 | I626 | S66 | EATA, column 5 |  | 18.9 (JPEG) | 18.9 (JPEG) | **12.2 (JPEG)** | yes |
| 42 | I626 | S66 | SAR, column 2 |  | 208 (9.63) | 208 (9.63) | **217 (10.05)** | yes |
| 42 | I626 | S66 | SAR, column 3 |  | 25.0 (defocus blur) | 25.0 (defocus blur) | **26.1 (defocus blur)** | yes |
| 42 | I626 | S66 | SAR, column 4 |  | 31 (2.30) | 31 (2.30) | **58 (4.30)** | yes |
| 42 | I626 | S66 | SAR, column 5 |  | 16.7 (pixelate) | 16.7 (pixelate) | **20.0 (brightness)** | yes |

### supp/tab_n20.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 7 | I627 |  | Table S67, table row 7, column 4 | `Tent & 1 & A & 90.8 [87.2, 94.4] & 0 & 0.00 [0, 0] & 0.284 [0.073, 0.495] & 0.111 [0.039, 0.183] & 1.502 [0.98` | 90.8 [87.2, 94.4] | 90.8 [87.2, 94.4] | **91.9 [88.5, 95.2]** | yes |
| 7 | I627 |  | Table S67, table row 7, column 5 | `Tent & 1 & A & 90.8 [87.2, 94.4] & 0 & 0.00 [0, 0] & 0.284 [0.073, 0.495] & 0.111 [0.039, 0.183] & 1.502 [0.98` | 0 | 0 | 0 | yes |
| 7 | I627 |  | Table S67, table row 7, column 6 | `Tent & 1 & A & 90.8 [87.2, 94.4] & 0 & 0.00 [0, 0] & 0.284 [0.073, 0.495] & 0.111 [0.039, 0.183] & 1.502 [0.98` | 0.00 [0, 0] | 0.00 [0, 0] | 0.00 [0, 0] | yes |
| 7 | I627 |  | Table S67, table row 7, column 7 | `Tent & 1 & A & 90.8 [87.2, 94.4] & 0 & 0.00 [0, 0] & 0.284 [0.073, 0.495] & 0.111 [0.039, 0.183] & 1.502 [0.98` | 0.284 [0.073, 0.495] | 0.284 [0.073, 0.495] | **0.283 [0.071, 0.494]** | yes |
| 7 | I627 |  | Table S67, table row 7, column 8 | `Tent & 1 & A & 90.8 [87.2, 94.4] & 0 & 0.00 [0, 0] & 0.284 [0.073, 0.495] & 0.111 [0.039, 0.183] & 1.502 [0.98` | 0.111 [0.039, 0.183] | 0.111 [0.039, 0.183] | **0.108 [0.037, 0.180]** | yes |
| 7 | I627 |  | Table S67, table row 7, column 9 | `Tent & 1 & A & 90.8 [87.2, 94.4] & 0 & 0.00 [0, 0] & 0.284 [0.073, 0.495] & 0.111 [0.039, 0.183] & 1.502 [0.98` | 1.502 [0.985, 2.019] | 1.502 [0.985, 2.019] | **1.492 [0.975, 2.009]** | yes |
| 8 | I627 |  | Table S67, table row 8, column 4 | ` &  & B & 96.4 [93.9, 98.1] & 0 & 0.00 [0, 0] & 0.296 [0.073, 0.513] & 0.070 [0.025, 0.105] & 1.502 [0.985, 2.` | 96.4 [93.9, 98.1] | 96.4 [93.9, 98.1] | **96.2 [93.5, 98.0]** | yes |
| 8 | I627 |  | Table S67, table row 8, column 5 | ` &  & B & 96.4 [93.9, 98.1] & 0 & 0.00 [0, 0] & 0.296 [0.073, 0.513] & 0.070 [0.025, 0.105] & 1.502 [0.985, 2.` | 0 | 0 | 0 | yes |
| 8 | I627 |  | Table S67, table row 8, column 6 | ` &  & B & 96.4 [93.9, 98.1] & 0 & 0.00 [0, 0] & 0.296 [0.073, 0.513] & 0.070 [0.025, 0.105] & 1.502 [0.985, 2.` | 0.00 [0, 0] | 0.00 [0, 0] | 0.00 [0, 0] | yes |
| 8 | I627 |  | Table S67, table row 8, column 7 | ` &  & B & 96.4 [93.9, 98.1] & 0 & 0.00 [0, 0] & 0.296 [0.073, 0.513] & 0.070 [0.025, 0.105] & 1.502 [0.985, 2.` | 0.296 [0.073, 0.513] | 0.296 [0.073, 0.513] | **0.290 [0.071, 0.487]** | yes |
| 8 | I627 |  | Table S67, table row 8, column 8 | ` &  & B & 96.4 [93.9, 98.1] & 0 & 0.00 [0, 0] & 0.296 [0.073, 0.513] & 0.070 [0.025, 0.105] & 1.502 [0.985, 2.` | 0.070 [0.025, 0.105] | 0.070 [0.025, 0.105] | **0.078 [0.038, 0.141]** | yes |
| 8 | I627 |  | Table S67, table row 8, column 9 | ` &  & B & 96.4 [93.9, 98.1] & 0 & 0.00 [0, 0] & 0.296 [0.073, 0.513] & 0.070 [0.025, 0.105] & 1.502 [0.985, 2.` | 1.502 [0.985, 2.019] | 1.502 [0.985, 2.019] | **1.492 [0.975, 2.009]** | yes |
| 9 | I627 |  | Table S67, table row 9, column 4 | ` &  & B2 & 85.3 [74.6, 91.7] & 3 & 0.35 [0, 1] & 0.244 [0.073, 0.388] & 0.070 [0.025, 0.105] & 1.502 [0.985, 2` | 85.3 [74.6, 91.7] | 85.3 [74.6, 91.7] | **85.8 [73.7, 92.4]** | yes |
| 9 | I627 |  | Table S67, table row 9, column 5 | ` &  & B2 & 85.3 [74.6, 91.7] & 3 & 0.35 [0, 1] & 0.244 [0.073, 0.388] & 0.070 [0.025, 0.105] & 1.502 [0.985, 2` | 3 | 3 | **2** | yes |
| 9 | I627 |  | Table S67, table row 9, column 6 | ` &  & B2 & 85.3 [74.6, 91.7] & 3 & 0.35 [0, 1] & 0.244 [0.073, 0.388] & 0.070 [0.025, 0.105] & 1.502 [0.985, 2` | 0.35 [0, 1] | 0.35 [0, 1] | **0.25 [0, 1]** | yes |
| 9 | I627 |  | Table S67, table row 9, column 7 | ` &  & B2 & 85.3 [74.6, 91.7] & 3 & 0.35 [0, 1] & 0.244 [0.073, 0.388] & 0.070 [0.025, 0.105] & 1.502 [0.985, 2` | 0.244 [0.073, 0.388] | 0.244 [0.073, 0.388] | **0.251 [0.071, 0.388]** | yes |
| 9 | I627 |  | Table S67, table row 9, column 8 | ` &  & B2 & 85.3 [74.6, 91.7] & 3 & 0.35 [0, 1] & 0.244 [0.073, 0.388] & 0.070 [0.025, 0.105] & 1.502 [0.985, 2` | 0.070 [0.025, 0.105] | 0.070 [0.025, 0.105] | **0.078 [0.038, 0.141]** | yes |
| 9 | I627 |  | Table S67, table row 9, column 9 | ` &  & B2 & 85.3 [74.6, 91.7] & 3 & 0.35 [0, 1] & 0.244 [0.073, 0.388] & 0.070 [0.025, 0.105] & 1.502 [0.985, 2` | 1.502 [0.985, 2.019] | 1.502 [0.985, 2.019] | **1.492 [0.975, 2.009]** | yes |
| 10 | I627 |  | Table S67, table row 10, column 4 | ` & 5 & A & 12.3 [0.0, 24.6] & 20 & 2.00 [0, 4] & 0.026 [0.000, 0.051] & 0.027 [0.000, 0.055] & 0.093 [0.000, 0` | 12.3 [0.0, 24.6] | 12.3 [0.0, 24.6] | **11.6 [0.0, 23.1]** | yes |
| 10 | I627 |  | Table S67, table row 10, column 5 | ` & 5 & A & 12.3 [0.0, 24.6] & 20 & 2.00 [0, 4] & 0.026 [0.000, 0.051] & 0.027 [0.000, 0.055] & 0.093 [0.000, 0` | 20 | 20 | 20 | yes |
| 10 | I627 |  | Table S67, table row 10, column 6 | ` & 5 & A & 12.3 [0.0, 24.6] & 20 & 2.00 [0, 4] & 0.026 [0.000, 0.051] & 0.027 [0.000, 0.055] & 0.093 [0.000, 0` | 2.00 [0, 4] | 2.00 [0, 4] | **2.50 [0, 5]** | yes |
| 10 | I627 |  | Table S67, table row 10, column 7 | ` & 5 & A & 12.3 [0.0, 24.6] & 20 & 2.00 [0, 4] & 0.026 [0.000, 0.051] & 0.027 [0.000, 0.055] & 0.093 [0.000, 0` | 0.026 [0.000, 0.051] | 0.026 [0.000, 0.051] | **0.027 [0.000, 0.053]** | yes |
| 10 | I627 |  | Table S67, table row 10, column 8 | ` & 5 & A & 12.3 [0.0, 24.6] & 20 & 2.00 [0, 4] & 0.026 [0.000, 0.051] & 0.027 [0.000, 0.055] & 0.093 [0.000, 0` | 0.027 [0.000, 0.055] | 0.027 [0.000, 0.055] | **0.037 [0.000, 0.073]** | yes |
| 10 | I627 |  | Table S67, table row 10, column 9 | ` & 5 & A & 12.3 [0.0, 24.6] & 20 & 2.00 [0, 4] & 0.026 [0.000, 0.051] & 0.027 [0.000, 0.055] & 0.093 [0.000, 0` | 0.093 [0.000, 0.186] | 0.093 [0.000, 0.186] | **0.091 [0.000, 0.182]** | yes |
| 11 | I627 |  | Table S67, table row 11, column 4 | ` &  & B & 30.4 [6.7, 59.8] & 20 & 3.50 [0, 21] & 0.032 [0.000, 0.081] & 0.037 [0.000, 0.095] & 0.093 [0.000, 0` | 30.4 [6.7, 59.8] | 30.4 [6.7, 59.8] | **31.8 [4.8, 68.9]** | yes |
| 11 | I627 |  | Table S67, table row 11, column 5 | ` &  & B & 30.4 [6.7, 59.8] & 20 & 3.50 [0, 21] & 0.032 [0.000, 0.081] & 0.037 [0.000, 0.095] & 0.093 [0.000, 0` | 20 | 20 | 20 | yes |
| 11 | I627 |  | Table S67, table row 11, column 6 | ` &  & B & 30.4 [6.7, 59.8] & 20 & 3.50 [0, 21] & 0.032 [0.000, 0.081] & 0.037 [0.000, 0.095] & 0.093 [0.000, 0` | 3.50 [0, 21] | 3.50 [0, 21] | **5.10 [0, 25]** | yes |
| 11 | I627 |  | Table S67, table row 11, column 7 | ` &  & B & 30.4 [6.7, 59.8] & 20 & 3.50 [0, 21] & 0.032 [0.000, 0.081] & 0.037 [0.000, 0.095] & 0.093 [0.000, 0` | 0.032 [0.000, 0.081] | 0.032 [0.000, 0.081] | **0.033 [0.000, 0.081]** | yes |
| 11 | I627 |  | Table S67, table row 11, column 8 | ` &  & B & 30.4 [6.7, 59.8] & 20 & 3.50 [0, 21] & 0.032 [0.000, 0.081] & 0.037 [0.000, 0.095] & 0.093 [0.000, 0` | 0.037 [0.000, 0.095] | 0.037 [0.000, 0.095] | **0.036 [0.000, 0.094]** | yes |
| 11 | I627 |  | Table S67, table row 11, column 9 | ` &  & B & 30.4 [6.7, 59.8] & 20 & 3.50 [0, 21] & 0.032 [0.000, 0.081] & 0.037 [0.000, 0.095] & 0.093 [0.000, 0` | 0.093 [0.000, 0.186] | 0.093 [0.000, 0.186] | **0.091 [0.000, 0.182]** | yes |
| 12 | I627 |  | Table S67, table row 12, column 4 | ` &  & B2 & 39.7 [7.8, 82.2] & 19 & 2.30 [0, 18] & 0.114 [0.000, 0.454] & 0.037 [0.000, 0.095] & 0.093 [0.000, ` | 39.7 [7.8, 82.2] | 39.7 [7.8, 82.2] | **41.5 [5.0, 81.5]** | yes |
| 12 | I627 |  | Table S67, table row 12, column 5 | ` &  & B2 & 39.7 [7.8, 82.2] & 19 & 2.30 [0, 18] & 0.114 [0.000, 0.454] & 0.037 [0.000, 0.095] & 0.093 [0.000, ` | 19 | 19 | 19 | yes |
| 12 | I627 |  | Table S67, table row 12, column 6 | ` &  & B2 & 39.7 [7.8, 82.2] & 19 & 2.30 [0, 18] & 0.114 [0.000, 0.454] & 0.037 [0.000, 0.095] & 0.093 [0.000, ` | 2.30 [0, 18] | 2.30 [0, 18] | **3.00 [0, 17]** | yes |
| 12 | I627 |  | Table S67, table row 12, column 7 | ` &  & B2 & 39.7 [7.8, 82.2] & 19 & 2.30 [0, 18] & 0.114 [0.000, 0.454] & 0.037 [0.000, 0.095] & 0.093 [0.000, ` | 0.114 [0.000, 0.454] | 0.114 [0.000, 0.454] | **0.100 [0.000, 0.469]** | yes |
| 12 | I627 |  | Table S67, table row 12, column 8 | ` &  & B2 & 39.7 [7.8, 82.2] & 19 & 2.30 [0, 18] & 0.114 [0.000, 0.454] & 0.037 [0.000, 0.095] & 0.093 [0.000, ` | 0.037 [0.000, 0.095] | 0.037 [0.000, 0.095] | **0.036 [0.000, 0.094]** | yes |
| 12 | I627 |  | Table S67, table row 12, column 9 | ` &  & B2 & 39.7 [7.8, 82.2] & 19 & 2.30 [0, 18] & 0.114 [0.000, 0.454] & 0.037 [0.000, 0.095] & 0.093 [0.000, ` | 0.093 [0.000, 0.186] | 0.093 [0.000, 0.186] | **0.091 [0.000, 0.182]** | yes |
| 14 | I627 |  | Table S67, table row 14, column 4 | `EATA & 1 & A & 75.0 [59.8, 90.2] & 14 & 0.00 [0, 0] & 0.267 [0.044, 0.490] & 0.644 [0.276, 1.012] & 0.644 [0.2` | 75.0 [59.8, 90.2] | 75.0 [59.8, 90.2] | **83.1 [72.6, 93.5]** | yes |
| 14 | I627 |  | Table S67, table row 14, column 5 | `EATA & 1 & A & 75.0 [59.8, 90.2] & 14 & 0.00 [0, 0] & 0.267 [0.044, 0.490] & 0.644 [0.276, 1.012] & 0.644 [0.2` | 14 | 14 | **6** | yes |
| 14 | I627 |  | Table S67, table row 14, column 6 | `EATA & 1 & A & 75.0 [59.8, 90.2] & 14 & 0.00 [0, 0] & 0.267 [0.044, 0.490] & 0.644 [0.276, 1.012] & 0.644 [0.2` | 0.00 [0, 0] | 0.00 [0, 0] | 0.00 [0, 0] | yes |
| 14 | I627 |  | Table S67, table row 14, column 7 | `EATA & 1 & A & 75.0 [59.8, 90.2] & 14 & 0.00 [0, 0] & 0.267 [0.044, 0.490] & 0.644 [0.276, 1.012] & 0.644 [0.2` | 0.267 [0.044, 0.490] | 0.267 [0.044, 0.490] | **0.276 [0.058, 0.494]** | yes |
| 14 | I627 |  | Table S67, table row 14, column 8 | `EATA & 1 & A & 75.0 [59.8, 90.2] & 14 & 0.00 [0, 0] & 0.267 [0.044, 0.490] & 0.644 [0.276, 1.012] & 0.644 [0.2` | 0.644 [0.276, 1.012] | 0.644 [0.276, 1.012] | **0.640 [0.276, 1.004]** | yes |
| 14 | I627 |  | Table S67, table row 14, column 9 | `EATA & 1 & A & 75.0 [59.8, 90.2] & 14 & 0.00 [0, 0] & 0.267 [0.044, 0.490] & 0.644 [0.276, 1.012] & 0.644 [0.2` | 0.644 [0.276, 1.012] | 0.644 [0.276, 1.012] | **0.640 [0.276, 1.004]** | yes |
| 15 | I627 |  | Table S67, table row 15, column 4 | ` &  & B & 96.2 [93.3, 98.5] & 0 & 0.00 [0, 0] & 0.272 [0.044, 0.490] & 0.091 [0.036, 0.196] & 0.644 [0.276, 1.` | 96.2 [93.3, 98.5] | 96.2 [93.3, 98.5] | **96.0 [93.1, 99.3]** | yes |
| 15 | I627 |  | Table S67, table row 15, column 5 | ` &  & B & 96.2 [93.3, 98.5] & 0 & 0.00 [0, 0] & 0.272 [0.044, 0.490] & 0.091 [0.036, 0.196] & 0.644 [0.276, 1.` | 0 | 0 | 0 | yes |
| 15 | I627 |  | Table S67, table row 15, column 6 | ` &  & B & 96.2 [93.3, 98.5] & 0 & 0.00 [0, 0] & 0.272 [0.044, 0.490] & 0.091 [0.036, 0.196] & 0.644 [0.276, 1.` | 0.00 [0, 0] | 0.00 [0, 0] | 0.00 [0, 0] | yes |
| 15 | I627 |  | Table S67, table row 15, column 7 | ` &  & B & 96.2 [93.3, 98.5] & 0 & 0.00 [0, 0] & 0.272 [0.044, 0.490] & 0.091 [0.036, 0.196] & 0.644 [0.276, 1.` | 0.272 [0.044, 0.490] | 0.272 [0.044, 0.490] | **0.278 [0.052, 0.494]** | yes |
| 15 | I627 |  | Table S67, table row 15, column 8 | ` &  & B & 96.2 [93.3, 98.5] & 0 & 0.00 [0, 0] & 0.272 [0.044, 0.490] & 0.091 [0.036, 0.196] & 0.644 [0.276, 1.` | 0.091 [0.036, 0.196] | 0.091 [0.036, 0.196] | **0.086 [0.044, 0.191]** | yes |
| 15 | I627 |  | Table S67, table row 15, column 9 | ` &  & B & 96.2 [93.3, 98.5] & 0 & 0.00 [0, 0] & 0.272 [0.044, 0.490] & 0.091 [0.036, 0.196] & 0.644 [0.276, 1.` | 0.644 [0.276, 1.012] | 0.644 [0.276, 1.012] | **0.640 [0.276, 1.004]** | yes |
| 16 | I627 |  | Table S67, table row 16, column 4 | ` &  & B2 & 82.9 [66.9, 93.1] & 8 & 0.00 [0, 0] & 0.259 [0.037, 0.490] & 0.091 [0.036, 0.196] & 0.644 [0.276, 1` | 82.9 [66.9, 93.1] | 82.9 [66.9, 93.1] | **81.6 [62.0, 91.9]** | yes |
| 16 | I627 |  | Table S67, table row 16, column 5 | ` &  & B2 & 82.9 [66.9, 93.1] & 8 & 0.00 [0, 0] & 0.259 [0.037, 0.490] & 0.091 [0.036, 0.196] & 0.644 [0.276, 1` | 8 | 8 | **7** | yes |
| 16 | I627 |  | Table S67, table row 16, column 6 | ` &  & B2 & 82.9 [66.9, 93.1] & 8 & 0.00 [0, 0] & 0.259 [0.037, 0.490] & 0.091 [0.036, 0.196] & 0.644 [0.276, 1` | 0.00 [0, 0] | 0.00 [0, 0] | **0.05 [0, 1]** | yes |
| 16 | I627 |  | Table S67, table row 16, column 7 | ` &  & B2 & 82.9 [66.9, 93.1] & 8 & 0.00 [0, 0] & 0.259 [0.037, 0.490] & 0.091 [0.036, 0.196] & 0.644 [0.276, 1` | 0.259 [0.037, 0.490] | 0.259 [0.037, 0.490] | **0.240 [0.039, 0.482]** | yes |
| 16 | I627 |  | Table S67, table row 16, column 8 | ` &  & B2 & 82.9 [66.9, 93.1] & 8 & 0.00 [0, 0] & 0.259 [0.037, 0.490] & 0.091 [0.036, 0.196] & 0.644 [0.276, 1` | 0.091 [0.036, 0.196] | 0.091 [0.036, 0.196] | **0.086 [0.044, 0.191]** | yes |
| 16 | I627 |  | Table S67, table row 16, column 9 | ` &  & B2 & 82.9 [66.9, 93.1] & 8 & 0.00 [0, 0] & 0.259 [0.037, 0.490] & 0.091 [0.036, 0.196] & 0.644 [0.276, 1` | 0.644 [0.276, 1.012] | 0.644 [0.276, 1.012] | **0.640 [0.276, 1.004]** | yes |
| 17 | I627 |  | Table S67, table row 17, column 4 | ` & 5 & A & 9.4 [0.0, 18.9] & 20 & 0.00 [0, 0] & 0.019 [0.000, 0.038] & 0.008 [0.000, 0.017] & 0.011 [0.000, 0.` | 9.4 [0.0, 18.9] | 9.4 [0.0, 18.9] | **9.3 [0.0, 18.5]** | yes |
| 17 | I627 |  | Table S67, table row 17, column 5 | ` & 5 & A & 9.4 [0.0, 18.9] & 20 & 0.00 [0, 0] & 0.019 [0.000, 0.038] & 0.008 [0.000, 0.017] & 0.011 [0.000, 0.` | 20 | 20 | 20 | yes |
| 17 | I627 |  | Table S67, table row 17, column 6 | ` & 5 & A & 9.4 [0.0, 18.9] & 20 & 0.00 [0, 0] & 0.019 [0.000, 0.038] & 0.008 [0.000, 0.017] & 0.011 [0.000, 0.` | 0.00 [0, 0] | 0.00 [0, 0] | **0.50 [0, 1]** | yes |
| 17 | I627 |  | Table S67, table row 17, column 7 | ` & 5 & A & 9.4 [0.0, 18.9] & 20 & 0.00 [0, 0] & 0.019 [0.000, 0.038] & 0.008 [0.000, 0.017] & 0.011 [0.000, 0.` | 0.019 [0.000, 0.038] | 0.019 [0.000, 0.038] | **0.015 [0.000, 0.029]** | yes |
| 17 | I627 |  | Table S67, table row 17, column 8 | ` & 5 & A & 9.4 [0.0, 18.9] & 20 & 0.00 [0, 0] & 0.019 [0.000, 0.038] & 0.008 [0.000, 0.017] & 0.011 [0.000, 0.` | 0.008 [0.000, 0.017] | 0.008 [0.000, 0.017] | **0.004 [0.000, 0.008]** | yes |
| 17 | I627 |  | Table S67, table row 17, column 9 | ` & 5 & A & 9.4 [0.0, 18.9] & 20 & 0.00 [0, 0] & 0.019 [0.000, 0.038] & 0.008 [0.000, 0.017] & 0.011 [0.000, 0.` | 0.011 [0.000, 0.023] | 0.011 [0.000, 0.023] | **0.012 [0.000, 0.025]** | yes |
| 18 | I627 |  | Table S67, table row 18, column 4 | ` &  & B & 25.5 [3.1, 54.8] & 20 & 0.25 [0, 2] & 0.042 [0.000, 0.140] & 0.005 [0.000, 0.012] & 0.011 [0.000, 0.` | 25.5 [3.1, 54.8] | 25.5 [3.1, 54.8] | **24.5 [3.5, 55.7]** | yes |
| 18 | I627 |  | Table S67, table row 18, column 5 | ` &  & B & 25.5 [3.1, 54.8] & 20 & 0.25 [0, 2] & 0.042 [0.000, 0.140] & 0.005 [0.000, 0.012] & 0.011 [0.000, 0.` | 20 | 20 | 20 | yes |
| 18 | I627 |  | Table S67, table row 18, column 6 | ` &  & B & 25.5 [3.1, 54.8] & 20 & 0.25 [0, 2] & 0.042 [0.000, 0.140] & 0.005 [0.000, 0.012] & 0.011 [0.000, 0.` | 0.25 [0, 2] | 0.25 [0, 2] | **0.65 [0, 4]** | yes |
| 18 | I627 |  | Table S67, table row 18, column 7 | ` &  & B & 25.5 [3.1, 54.8] & 20 & 0.25 [0, 2] & 0.042 [0.000, 0.140] & 0.005 [0.000, 0.012] & 0.011 [0.000, 0.` | 0.042 [0.000, 0.140] | 0.042 [0.000, 0.140] | **0.055 [0.000, 0.140]** | yes |
| 18 | I627 |  | Table S67, table row 18, column 8 | ` &  & B & 25.5 [3.1, 54.8] & 20 & 0.25 [0, 2] & 0.042 [0.000, 0.140] & 0.005 [0.000, 0.012] & 0.011 [0.000, 0.` | 0.005 [0.000, 0.012] | 0.005 [0.000, 0.012] | **0.008 [0.000, 0.024]** | yes |
| 18 | I627 |  | Table S67, table row 18, column 9 | ` &  & B & 25.5 [3.1, 54.8] & 20 & 0.25 [0, 2] & 0.042 [0.000, 0.140] & 0.005 [0.000, 0.012] & 0.011 [0.000, 0.` | 0.011 [0.000, 0.023] | 0.011 [0.000, 0.023] | **0.012 [0.000, 0.025]** | yes |
| 19 | I627 |  | Table S67, table row 19, column 4 | ` &  & B2 & 36.4 [4.1, 66.9] & 20 & 0.15 [0, 1] & 0.067 [0.000, 0.208] & 0.005 [0.000, 0.012] & 0.011 [0.000, 0` | 36.4 [4.1, 66.9] | 36.4 [4.1, 66.9] | **33.9 [5.2, 73.9]** | yes |
| 19 | I627 |  | Table S67, table row 19, column 5 | ` &  & B2 & 36.4 [4.1, 66.9] & 20 & 0.15 [0, 1] & 0.067 [0.000, 0.208] & 0.005 [0.000, 0.012] & 0.011 [0.000, 0` | 20 | 20 | 20 | yes |
| 19 | I627 |  | Table S67, table row 19, column 6 | ` &  & B2 & 36.4 [4.1, 66.9] & 20 & 0.15 [0, 1] & 0.067 [0.000, 0.208] & 0.005 [0.000, 0.012] & 0.011 [0.000, 0` | 0.15 [0, 1] | 0.15 [0, 1] | **0.40 [0, 4]** | yes |
| 19 | I627 |  | Table S67, table row 19, column 7 | ` &  & B2 & 36.4 [4.1, 66.9] & 20 & 0.15 [0, 1] & 0.067 [0.000, 0.208] & 0.005 [0.000, 0.012] & 0.011 [0.000, 0` | 0.067 [0.000, 0.208] | 0.067 [0.000, 0.208] | **0.070 [0.000, 0.313]** | yes |
| 19 | I627 |  | Table S67, table row 19, column 8 | ` &  & B2 & 36.4 [4.1, 66.9] & 20 & 0.15 [0, 1] & 0.067 [0.000, 0.208] & 0.005 [0.000, 0.012] & 0.011 [0.000, 0` | 0.005 [0.000, 0.012] | 0.005 [0.000, 0.012] | **0.008 [0.000, 0.024]** | yes |
| 19 | I627 |  | Table S67, table row 19, column 9 | ` &  & B2 & 36.4 [4.1, 66.9] & 20 & 0.15 [0, 1] & 0.067 [0.000, 0.208] & 0.005 [0.000, 0.012] & 0.011 [0.000, 0` | 0.011 [0.000, 0.023] | 0.011 [0.000, 0.023] | **0.012 [0.000, 0.025]** | yes |
| 21 | I627 |  | Table S67, table row 21, column 4 | `SAR & 1 & A & 16.9 [0.2, 33.7] & 20 & 112.00 [3, 221] & 0.067 [0.001, 0.133] & 0.067 [0.001, 0.133] & 0.067 [0` | 16.9 [0.2, 33.7] | 16.9 [0.2, 33.7] | **13.6 [0.0, 27.2]** | yes |
| 21 | I627 |  | Table S67, table row 21, column 5 | `SAR & 1 & A & 16.9 [0.2, 33.7] & 20 & 112.00 [3, 221] & 0.067 [0.001, 0.133] & 0.067 [0.001, 0.133] & 0.067 [0` | 20 | 20 | 20 | yes |
| 21 | I627 |  | Table S67, table row 21, column 6 | `SAR & 1 & A & 16.9 [0.2, 33.7] & 20 & 112.00 [3, 221] & 0.067 [0.001, 0.133] & 0.067 [0.001, 0.133] & 0.067 [0` | 112.00 [3, 221] | 112.00 [3, 221] | 112.00 [3, 221] | yes |
| 21 | I627 |  | Table S67, table row 21, column 7 | `SAR & 1 & A & 16.9 [0.2, 33.7] & 20 & 112.00 [3, 221] & 0.067 [0.001, 0.133] & 0.067 [0.001, 0.133] & 0.067 [0` | 0.067 [0.001, 0.133] | 0.067 [0.001, 0.133] | 0.067 [0.001, 0.133] | yes |
| 21 | I627 |  | Table S67, table row 21, column 8 | `SAR & 1 & A & 16.9 [0.2, 33.7] & 20 & 112.00 [3, 221] & 0.067 [0.001, 0.133] & 0.067 [0.001, 0.133] & 0.067 [0` | 0.067 [0.001, 0.133] | 0.067 [0.001, 0.133] | 0.067 [0.001, 0.133] | yes |
| 21 | I627 |  | Table S67, table row 21, column 9 | `SAR & 1 & A & 16.9 [0.2, 33.7] & 20 & 112.00 [3, 221] & 0.067 [0.001, 0.133] & 0.067 [0.001, 0.133] & 0.067 [0` | 0.067 [0.001, 0.133] | 0.067 [0.001, 0.133] | 0.067 [0.001, 0.133] | yes |
| 22 | I627 |  | Table S67, table row 22, column 4 | ` &  & B & 83.3 [67.6, 100.0] & 10 & 0.25 [0, 1] & 0.293 [0.054, 0.696] & 0.067 [0.001, 0.133] & 0.067 [0.001, ` | 83.3 [67.6, 100.0] | 83.3 [67.6, 100.0] | **83.5 [68.0, 100.0]** | yes |
| 22 | I627 |  | Table S67, table row 22, column 5 | ` &  & B & 83.3 [67.6, 100.0] & 10 & 0.25 [0, 1] & 0.293 [0.054, 0.696] & 0.067 [0.001, 0.133] & 0.067 [0.001, ` | 10 | 10 | 10 | yes |
| 22 | I627 |  | Table S67, table row 22, column 6 | ` &  & B & 83.3 [67.6, 100.0] & 10 & 0.25 [0, 1] & 0.293 [0.054, 0.696] & 0.067 [0.001, 0.133] & 0.067 [0.001, ` | 0.25 [0, 1] | 0.25 [0, 1] | **0.35 [0, 2]** | yes |
| 22 | I627 |  | Table S67, table row 22, column 7 | ` &  & B & 83.3 [67.6, 100.0] & 10 & 0.25 [0, 1] & 0.293 [0.054, 0.696] & 0.067 [0.001, 0.133] & 0.067 [0.001, ` | 0.293 [0.054, 0.696] | 0.293 [0.054, 0.696] | **0.286 [0.054, 0.678]** | yes |
| 22 | I627 |  | Table S67, table row 22, column 8 | ` &  & B & 83.3 [67.6, 100.0] & 10 & 0.25 [0, 1] & 0.293 [0.054, 0.696] & 0.067 [0.001, 0.133] & 0.067 [0.001, ` | 0.067 [0.001, 0.133] | 0.067 [0.001, 0.133] | 0.067 [0.001, 0.133] | yes |
| 22 | I627 |  | Table S67, table row 22, column 9 | ` &  & B & 83.3 [67.6, 100.0] & 10 & 0.25 [0, 1] & 0.293 [0.054, 0.696] & 0.067 [0.001, 0.133] & 0.067 [0.001, ` | 0.067 [0.001, 0.133] | 0.067 [0.001, 0.133] | 0.067 [0.001, 0.133] | yes |
| 23 | I627 |  | Table S67, table row 23, column 4 | ` &  & B2 & 73.5 [47.4, 96.9] & 11 & 12.85 [0, 221] & 0.205 [0.024, 0.653] & 0.067 [0.001, 0.133] & 0.067 [0.00` | 73.5 [47.4, 96.9] | 73.5 [47.4, 96.9] | **73.4 [50.6, 96.7]** | yes |
| 23 | I627 |  | Table S67, table row 23, column 5 | ` &  & B2 & 73.5 [47.4, 96.9] & 11 & 12.85 [0, 221] & 0.205 [0.024, 0.653] & 0.067 [0.001, 0.133] & 0.067 [0.00` | 11 | 11 | 11 | yes |
| 23 | I627 |  | Table S67, table row 23, column 6 | ` &  & B2 & 73.5 [47.4, 96.9] & 11 & 12.85 [0, 221] & 0.205 [0.024, 0.653] & 0.067 [0.001, 0.133] & 0.067 [0.00` | 12.85 [0, 221] | 12.85 [0, 221] | **12.90 [0, 221]** | yes |
| 23 | I627 |  | Table S67, table row 23, column 7 | ` &  & B2 & 73.5 [47.4, 96.9] & 11 & 12.85 [0, 221] & 0.205 [0.024, 0.653] & 0.067 [0.001, 0.133] & 0.067 [0.00` | 0.205 [0.024, 0.653] | 0.205 [0.024, 0.653] | **0.197 [0.024, 0.501]** | yes |
| 23 | I627 |  | Table S67, table row 23, column 8 | ` &  & B2 & 73.5 [47.4, 96.9] & 11 & 12.85 [0, 221] & 0.205 [0.024, 0.653] & 0.067 [0.001, 0.133] & 0.067 [0.00` | 0.067 [0.001, 0.133] | 0.067 [0.001, 0.133] | 0.067 [0.001, 0.133] | yes |
| 23 | I627 |  | Table S67, table row 23, column 9 | ` &  & B2 & 73.5 [47.4, 96.9] & 11 & 12.85 [0, 221] & 0.205 [0.024, 0.653] & 0.067 [0.001, 0.133] & 0.067 [0.00` | 0.067 [0.001, 0.133] | 0.067 [0.001, 0.133] | 0.067 [0.001, 0.133] | yes |
| 24 | I627 |  | Table S67, table row 24, column 4 | ` & 5 & A & 4.1 [0.0, 8.1] & 20 & 0.00 [0, 0] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.0` | 4.1 [0.0, 8.1] | 4.1 [0.0, 8.1] | **4.4 [0.0, 8.7]** | yes |
| 24 | I627 |  | Table S67, table row 24, column 5 | ` & 5 & A & 4.1 [0.0, 8.1] & 20 & 0.00 [0, 0] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.0` | 20 | 20 | 20 | yes |
| 24 | I627 |  | Table S67, table row 24, column 6 | ` & 5 & A & 4.1 [0.0, 8.1] & 20 & 0.00 [0, 0] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.0` | 0.00 [0, 0] | 0.00 [0, 0] | 0.00 [0, 0] | yes |
| 24 | I627 |  | Table S67, table row 24, column 7 | ` & 5 & A & 4.1 [0.0, 8.1] & 20 & 0.00 [0, 0] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.0` | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | yes |
| 24 | I627 |  | Table S67, table row 24, column 8 | ` & 5 & A & 4.1 [0.0, 8.1] & 20 & 0.00 [0, 0] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.0` | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | yes |
| 24 | I627 |  | Table S67, table row 24, column 9 | ` & 5 & A & 4.1 [0.0, 8.1] & 20 & 0.00 [0, 0] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.0` | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | yes |
| 25 | I627 |  | Table S67, table row 25, column 4 | ` &  & B & 12.7 [0.0, 29.6] & 20 & 0.00 [0, 0] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.` | 12.7 [0.0, 29.6] | 12.7 [0.0, 29.6] | **12.4 [0.0, 29.8]** | yes |
| 25 | I627 |  | Table S67, table row 25, column 5 | ` &  & B & 12.7 [0.0, 29.6] & 20 & 0.00 [0, 0] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.` | 20 | 20 | 20 | yes |
| 25 | I627 |  | Table S67, table row 25, column 6 | ` &  & B & 12.7 [0.0, 29.6] & 20 & 0.00 [0, 0] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.` | 0.00 [0, 0] | 0.00 [0, 0] | 0.00 [0, 0] | yes |
| 25 | I627 |  | Table S67, table row 25, column 7 | ` &  & B & 12.7 [0.0, 29.6] & 20 & 0.00 [0, 0] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.` | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | yes |
| 25 | I627 |  | Table S67, table row 25, column 8 | ` &  & B & 12.7 [0.0, 29.6] & 20 & 0.00 [0, 0] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.` | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | yes |
| 25 | I627 |  | Table S67, table row 25, column 9 | ` &  & B & 12.7 [0.0, 29.6] & 20 & 0.00 [0, 0] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.` | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | yes |
| 26 | I627 |  | Table S67, table row 26, column 4 | ` &  & B2 & 17.1 [0.0, 45.0] & 20 & 0.00 [0, 0] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0` | 17.1 [0.0, 45.0] | 17.1 [0.0, 45.0] | **16.9 [0.0, 44.8]** | yes |
| 26 | I627 |  | Table S67, table row 26, column 5 | ` &  & B2 & 17.1 [0.0, 45.0] & 20 & 0.00 [0, 0] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0` | 20 | 20 | 20 | yes |
| 26 | I627 |  | Table S67, table row 26, column 6 | ` &  & B2 & 17.1 [0.0, 45.0] & 20 & 0.00 [0, 0] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0` | 0.00 [0, 0] | 0.00 [0, 0] | 0.00 [0, 0] | yes |
| 26 | I627 |  | Table S67, table row 26, column 7 | ` &  & B2 & 17.1 [0.0, 45.0] & 20 & 0.00 [0, 0] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0` | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | yes |
| 26 | I627 |  | Table S67, table row 26, column 8 | ` &  & B2 & 17.1 [0.0, 45.0] & 20 & 0.00 [0, 0] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0` | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | yes |
| 26 | I627 |  | Table S67, table row 26, column 9 | ` &  & B2 & 17.1 [0.0, 45.0] & 20 & 0.00 [0, 0] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0` | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | yes |

### supp/tab_n21.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
|  | I628 | S68 | , CIFAR-10-C Tent, column 2 |  | 5 | 5 | 5 | yes |
|  | I628 | S68 | , CIFAR-10-C Tent, column 3 |  | 0.124 (1,197/4) | 0.124 (1,197/4) | **0.118 (1,184/1)** | yes |
|  | I628 | S68 | , CIFAR-10-C Tent, column 4 |  | 0.089 (1,239/6) | 0.089 (1,239/6) | **0.078 (1,244/8)** | yes |
|  | I628 | S68 | , CIFAR-10-C Tent, column 5 |  | 0.287 (1,529/165) | 0.287 (1,529/165) | **0.269 (1,521/160)** | yes |
|  | I628 | S68 | , CIFAR-10-C Tent, column 6 |  | 0.215 (1,073/0) | 0.215 (1,073/0) | **0.221 (1,070/0)** | yes |
|  | I628 | S68 | , CIFAR-10-C Tent, column 7 |  | 0.143 (1,180/1) | 0.143 (1,180/1) | **0.099 (1,207/1)** | yes |
|  | I628 | S68 | , CIFAR-10-C Tent, column 8 |  | 0.226 (1,083/4) | 0.226 (1,083/4) | **0.229 (1,082/4)** | yes |
|  | I628 | S68 | , CIFAR-10-C Tent, column 2 |  | 20 | 20 | 20 | yes |
|  | I628 | S68 | , CIFAR-10-C Tent, column 3 |  | 0.215 (1,073/0) | 0.215 (1,073/0) | **0.214 (1,077/0)** | yes |
|  | I628 | S68 | , CIFAR-10-C Tent, column 4 |  | 0.114 (1,201/1) | 0.114 (1,201/1) | **0.105 (1,212/2)** | yes |
|  | I628 | S68 | , CIFAR-10-C Tent, column 5 |  | 1.083 (1,529/165) | 1.083 (1,529/165) | **1.007 (1,521/160)** | yes |
|  | I628 | S68 | , CIFAR-10-C Tent, column 6 |  | 0.215 (1,073/0) | 0.215 (1,073/0) | **0.221 (1,070/0)** | yes |
|  | I628 | S68 | , CIFAR-10-C Tent, column 7 |  | 0.146 (1,180/1) | 0.146 (1,180/1) | **0.102 (1,207/1)** | yes |
|  | I628 | S68 | , CIFAR-10-C Tent, column 8 |  | 0.233 (1,080/3) | 0.233 (1,080/3) | **0.237 (1,079/3)** | yes |
|  | I628 | S68 | , CIFAR-10-C EATA, column 2 |  | 5 | 5 | 5 | yes |
|  | I628 | S68 | , CIFAR-10-C EATA, column 3 |  | 0.076 (1,343/4) | 0.076 (1,343/4) | **0.077 (1,339/5)** | yes |
|  | I628 | S68 | , CIFAR-10-C EATA, column 4 |  | 0.059 (1,390/8) | 0.059 (1,390/8) | **0.062 (1,414/16)** | yes |
|  | I628 | S68 | , CIFAR-10-C EATA, column 5 |  | 0.108 (1,644/108) | 0.108 (1,644/108) | **0.113 (1,635/105)** | yes |
|  | I628 | S68 | , CIFAR-10-C EATA, column 6 |  | 0.156 (1,217/1) | 0.156 (1,217/1) | **0.151 (1,222/1)** | yes |
|  | I628 | S68 | , CIFAR-10-C EATA, column 7 |  | 0.091 (1,315/2) | 0.091 (1,315/2) | **0.087 (1,323/3)** | yes |
|  | I628 | S68 | , CIFAR-10-C EATA, column 8 |  | 0.066 (1,382/12) | 0.066 (1,382/12) | **0.067 (1,382/13)** | yes |
|  | I628 | S68 | , CIFAR-10-C EATA, column 2 |  | 20 | 20 | 20 | yes |
|  | I628 | S68 | , CIFAR-10-C EATA, column 3 |  | 0.152 (1,227/1) | 0.152 (1,227/1) | **0.156 (1,223/1)** | yes |
|  | I628 | S68 | , CIFAR-10-C EATA, column 4 |  | 0.087 (1,334/2) | 0.087 (1,334/2) | **0.085 (1,338/3)** | yes |
|  | I628 | S68 | , CIFAR-10-C EATA, column 5 |  | 0.397 (1,644/108) | 0.397 (1,644/108) | **0.416 (1,635/105)** | yes |
|  | I628 | S68 | , CIFAR-10-C EATA, column 6 |  | 0.162 (1,217/1) | 0.162 (1,217/1) | **0.157 (1,222/1)** | yes |
|  | I628 | S68 | , CIFAR-10-C EATA, column 7 |  | 0.099 (1,315/2) | 0.099 (1,315/2) | **0.095 (1,323/3)** | yes |
|  | I628 | S68 | , CIFAR-10-C EATA, column 8 |  | 0.094 (1,380/11) | 0.094 (1,380/11) | **0.086 (1,352/5)** | yes |
|  | I628 | S68 | , CIFAR-10-C SAR, column 2 |  | 5 | 5 | 5 | yes |
|  | I628 | S68 | , CIFAR-10-C SAR, column 3 |  | 0.081 (1,618/7) | 0.081 (1,618/7) | **0.081 (1,617/7)** | yes |
|  | I628 | S68 | , CIFAR-10-C SAR, column 4 |  | 0.051 (1,744/20) | 0.051 (1,744/20) | **0.050 (1,758/22)** | yes |
|  | I628 | S68 | , CIFAR-10-C SAR, column 5 |  | 0.168 (2,160/224) | 0.168 (2,160/224) | 0.168 (2,160/224) | yes |
|  | I628 | S68 | , CIFAR-10-C SAR, column 6 |  | 0.129 (1,493/2) | 0.129 (1,493/2) | **0.135 (1,484/1)** | yes |
|  | I628 | S68 | , CIFAR-10-C SAR, column 7 |  | 0.084 (1,608/6) | 0.084 (1,608/6) | **0.081 (1,617/7)** | yes |
|  | I628 | S68 | , CIFAR-10-C SAR, column 8 |  | 0.047 (1,788/29) | 0.047 (1,788/29) | 0.047 (1,788/29) | yes |
|  | I628 | S68 | , CIFAR-10-C SAR, column 2 |  | 20 | 20 | 20 | yes |
|  | I628 | S68 | , CIFAR-10-C SAR, column 3 |  | 0.124 (1,509/2) | 0.124 (1,509/2) | **0.126 (1,506/2)** | yes |
|  | I628 | S68 | , CIFAR-10-C SAR, column 4 |  | 0.091 (1,625/7) | 0.091 (1,625/7) | **0.088 (1,631/7)** | yes |
|  | I628 | S68 | , CIFAR-10-C SAR, column 5 |  | 0.671 (2,160/224) | 0.671 (2,160/224) | 0.671 (2,160/224) | yes |
|  | I628 | S68 | , CIFAR-10-C SAR, column 6 |  | 0.131 (1,493/2) | 0.131 (1,493/2) | **0.137 (1,484/1)** | yes |
|  | I628 | S68 | , CIFAR-10-C SAR, column 7 |  | 0.094 (1,608/6) | 0.094 (1,608/6) | **0.093 (1,617/7)** | yes |
|  | I628 | S68 | , CIFAR-10-C SAR, column 8 |  | 0.108 (1,766/29) | 0.108 (1,766/29) | 0.108 (1,766/29) | yes |
|  | I628 | S68 | , ImageNet-C Tent, column 2 |  | 5 | 5 | 5 | yes |
|  | I628 | S68 | , ImageNet-C Tent, column 3 |  | 1.239 (5/0) | 1.239 (5/0) | 1.239 (5/0) | yes |
|  | I628 | S68 | , ImageNet-C Tent, column 4 |  | 1.601 (1/1) | 1.601 (1/1) | 1.601 (1/1) | yes |
|  | I628 | S68 | , ImageNet-C Tent, column 5 |  | 2.191 (53/16) | 2.191 (53/16) | 2.191 (53/16) | yes |
|  | I628 | S68 | , ImageNet-C Tent, column 6 |  | 1.446 (0/0) | 1.446 (0/0) | 1.446 (0/0) | yes |
|  | I628 | S68 | , ImageNet-C Tent, column 7 |  | 1.446 (0/0) | 1.446 (0/0) | 1.446 (0/0) | yes |
|  | I628 | S68 | , ImageNet-C Tent, column 8 |  | 1.376 (35/7) | 1.376 (35/7) | 1.376 (35/7) | yes |
|  | I628 | S68 | , ImageNet-C Tent, column 2 |  | 20 | 20 | 20 | yes |
|  | I628 | S68 | , ImageNet-C Tent, column 3 |  | 1.323 (2/0) | 1.323 (2/0) | 1.323 (2/0) | yes |
|  | I628 | S68 | , ImageNet-C Tent, column 4 |  | 1.446 (0/0) | 1.446 (0/0) | 1.446 (0/0) | yes |
|  | I628 | S68 | , ImageNet-C Tent, column 5 |  | 7.458 (53/16) | 7.458 (53/16) | 7.458 (53/16) | yes |
|  | I628 | S68 | , ImageNet-C Tent, column 6 |  | 1.446 (0/0) | 1.446 (0/0) | 1.446 (0/0) | yes |
|  | I628 | S68 | , ImageNet-C Tent, column 7 |  | 1.446 (0/0) | 1.446 (0/0) | 1.446 (0/0) | yes |
|  | I628 | S68 | , ImageNet-C Tent, column 8 |  | 2.604 (16/5) | 2.604 (16/5) | 2.604 (16/5) | yes |
|  | I628 | S68 | , ImageNet-C EATA, column 2 |  | 5 | 5 | 5 | yes |
|  | I628 | S68 | , ImageNet-C EATA, column 3 |  | 0.218 (111/0) | 0.218 (111/0) | 0.218 (111/0) | yes |
|  | I628 | S68 | , ImageNet-C EATA, column 4 |  | 1.753 (62/0) | 1.753 (62/0) | 1.753 (62/0) | yes |
|  | I628 | S68 | , ImageNet-C EATA, column 5 |  | 0.048 (134/2) | 0.048 (134/2) | 0.048 (134/2) | yes |
|  | I628 | S68 | , ImageNet-C EATA, column 6 |  | 0.694 (86/0) | 0.694 (86/0) | 0.694 (86/0) | yes |
|  | I628 | S68 | , ImageNet-C EATA, column 7 |  | 1.879 (52/0) | 1.879 (52/0) | 1.879 (52/0) | yes |
|  | I628 | S68 | , ImageNet-C EATA, column 8 |  | 0.444 (99/0) | 0.444 (99/0) | 0.444 (99/0) | yes |
|  | I628 | S68 | , ImageNet-C EATA, column 2 |  | 20 | 20 | 20 | yes |
|  | I628 | S68 | , ImageNet-C EATA, column 3 |  | 0.694 (86/0) | 0.694 (86/0) | 0.694 (86/0) | yes |
|  | I628 | S68 | , ImageNet-C EATA, column 4 |  | 1.851 (56/0) | 1.851 (56/0) | 1.851 (56/0) | yes |
|  | I628 | S68 | , ImageNet-C EATA, column 5 |  | 0.193 (134/2) | 0.193 (134/2) | 0.193 (134/2) | yes |
|  | I628 | S68 | , ImageNet-C EATA, column 6 |  | 0.694 (86/0) | 0.694 (86/0) | 0.694 (86/0) | yes |
|  | I628 | S68 | , ImageNet-C EATA, column 7 |  | 1.879 (52/0) | 1.879 (52/0) | 1.879 (52/0) | yes |
|  | I628 | S68 | , ImageNet-C EATA, column 8 |  | 0.444 (99/0) | 0.444 (99/0) | 0.444 (99/0) | yes |
|  | I628 | S68 | , ImageNet-C SAR, column 2 |  | 5 | 5 | 5 | yes |
|  | I628 | S68 | , ImageNet-C SAR, column 3 |  | 2.376 (37/0) | 2.376 (37/0) | 2.376 (37/0) | yes |
|  | I628 | S68 | , ImageNet-C SAR, column 4 |  | 1.828 (41/0) | 1.828 (41/0) | 1.828 (41/0) | yes |
|  | I628 | S68 | , ImageNet-C SAR, column 5 |  | 0.000 (114/0) | 0.000 (114/0) | 0.000 (114/0) | yes |
|  | I628 | S68 | , ImageNet-C SAR, column 6 |  | 2.599 (17/0) | 2.599 (17/0) | 2.599 (17/0) | yes |
|  | I628 | S68 | , ImageNet-C SAR, column 7 |  | 1.875 (39/0) | 1.875 (39/0) | 1.875 (39/0) | yes |
|  | I628 | S68 | , ImageNet-C SAR, column 8 |  | 0.211 (98/0) | 0.211 (98/0) | 0.211 (98/0) | yes |
|  | I628 | S68 | , ImageNet-C SAR, column 2 |  | 20 | 20 | 20 | yes |
|  | I628 | S68 | , ImageNet-C SAR, column 3 |  | 2.437 (28/0) | 2.437 (28/0) | 2.437 (28/0) | yes |
|  | I628 | S68 | , ImageNet-C SAR, column 4 |  | 1.875 (39/0) | 1.875 (39/0) | 1.875 (39/0) | yes |
|  | I628 | S68 | , ImageNet-C SAR, column 5 |  | 0.000 (114/0) | 0.000 (114/0) | 0.000 (114/0) | yes |
|  | I628 | S68 | , ImageNet-C SAR, column 6 |  | 2.599 (17/0) | 2.599 (17/0) | 2.599 (17/0) | yes |
|  | I628 | S68 | , ImageNet-C SAR, column 7 |  | 1.875 (39/0) | 1.875 (39/0) | 1.875 (39/0) | yes |
|  | I628 | S68 | , ImageNet-C SAR, column 8 |  | 0.211 (98/0) | 0.211 (98/0) | 0.211 (98/0) | yes |
|  | I628 | S68 | , weighted gate, scaled radius, column 7 |  | exclude 0 | exclude 0 | exclude 0 | yes |
|  | I628 | S68 | , CIFAR-10-C Tent, column 2 |  | 5 | 5 | 5 | yes |
|  | I628 | S68 | , CIFAR-10-C Tent, column 3 |  | 6 | 6 | 6 | yes |
|  | I628 | S68 | , CIFAR-10-C Tent, column 4 |  | $+0.198$ | $+0.198$ | **$+0.191$** | yes |
|  | I628 | S68 | , CIFAR-10-C Tent, column 5 |  | [$-0.017$, $+0.475$] | [$-0.017$, $+0.475$] | **[0.000, $+0.439$]** | yes |
|  | I628 | S68 | , CIFAR-10-C Tent, column 6 |  | [$-0.164$, $+0.559$] | [$-0.164$, $+0.559$] | **[$-0.133$, $+0.514$]** | yes |
|  | I628 | S68 | , CIFAR-10-C Tent, column 2 |  | 20 | 20 | 20 | yes |
|  | I628 | S68 | , CIFAR-10-C Tent, column 3 |  | 6 | 6 | 6 | yes |
|  | I628 | S68 | , CIFAR-10-C Tent, column 4 |  | $+0.968$ | $+0.968$ | **$+0.902$** | yes |
|  | I628 | S68 | , CIFAR-10-C Tent, column 5 |  | [$+0.127$, $+2.112$] | [$+0.127$, $+2.112$] | **[$+0.151$, $+1.913$]** | yes |
|  | I628 | S68 | , CIFAR-10-C Tent, column 6 |  | [$-0.528$, $+2.465$] | [$-0.528$, $+2.465$] | **[$-0.425$, $+2.228$]** | yes |
|  | I628 | S68 | , CIFAR-10-C EATA, column 2 |  | 5 | 5 | 5 | yes |
|  | I628 | S68 | , CIFAR-10-C EATA, column 3 |  | 6 | 6 | 6 | yes |
|  | I628 | S68 | , CIFAR-10-C EATA, column 4 |  | $+0.048$ | $+0.048$ | **$+0.052$** | yes |
|  | I628 | S68 | , CIFAR-10-C EATA, column 5 |  | [$-0.008$, $+0.129$] | [$-0.008$, $+0.129$] | **[$+0.001$, $+0.116$]** | yes |
|  | I628 | S68 | , CIFAR-10-C EATA, column 6 |  | [$-0.055$, $+0.152$] | [$-0.055$, $+0.152$] | **[$-0.035$, $+0.138$]** | yes |
|  | I628 | S68 | , CIFAR-10-C EATA, column 2 |  | 20 | 20 | 20 | yes |
|  | I628 | S68 | , CIFAR-10-C EATA, column 3 |  | 6 | 6 | 6 | yes |
|  | I628 | S68 | , CIFAR-10-C EATA, column 4 |  | $+0.310$ | $+0.310$ | **$+0.331$** | yes |
|  | I628 | S68 | , CIFAR-10-C EATA, column 5 |  | [$+0.102$, $+0.614$] | [$+0.102$, $+0.614$] | **[$+0.140$, $+0.560$]** | yes |
|  | I628 | S68 | , CIFAR-10-C EATA, column 6 |  | [$-0.068$, $+0.688$] | [$-0.068$, $+0.688$] | **[$+0.012$, $+0.649$]** | yes |
|  | I628 | S68 | , CIFAR-10-C SAR, column 2 |  | 5 | 5 | 5 | yes |
|  | I628 | S68 | , CIFAR-10-C SAR, column 3 |  | 6 | 6 | 6 | yes |
|  | I628 | S68 | , CIFAR-10-C SAR, column 4 |  | $+0.117$ | $+0.117$ | **$+0.118$** | yes |
|  | I628 | S68 | , CIFAR-10-C SAR, column 5 |  | [$+0.001$, $+0.237$] | [$+0.001$, $+0.237$] | **[$+0.002$, $+0.238$]** | yes |
|  | I628 | S68 | , CIFAR-10-C SAR, column 6 |  | [$-0.070$, $+0.303$] | [$-0.070$, $+0.303$] | **[$-0.069$, $+0.304$]** | yes |
|  | I628 | S68 | , CIFAR-10-C SAR, column 2 |  | 20 | 20 | 20 | yes |
|  | I628 | S68 | , CIFAR-10-C SAR, column 3 |  | 6 | 6 | 6 | yes |
|  | I628 | S68 | , CIFAR-10-C SAR, column 4 |  | $+0.580$ | $+0.580$ | **$+0.584$** | yes |
|  | I628 | S68 | , CIFAR-10-C SAR, column 5 |  | [$+0.031$, $+1.143$] | [$+0.031$, $+1.143$] | **[$+0.036$, $+1.145$]** | yes |
|  | I628 | S68 | , CIFAR-10-C SAR, column 6 |  | [$-0.284$, $+1.444$] | [$-0.284$, $+1.444$] | **[$-0.279$, $+1.446$]** | yes |
|  | I628 | S68 | , ImageNet-C Tent, column 2 |  | 5 | 5 | 5 | yes |
|  | I628 | S68 | , ImageNet-C Tent, column 3 |  | 9 | 9 | 9 | yes |
|  | I628 | S68 | , ImageNet-C Tent, column 4 |  | $+0.590$ | $+0.590$ | $+0.590$ | yes |
|  | I628 | S68 | , ImageNet-C Tent, column 5 |  | [$-1.077$, $+2.191$] | [$-1.077$, $+2.191$] | [$-1.077$, $+2.191$] | yes |
|  | I628 | S68 | , ImageNet-C Tent, column 6 |  | [$-1.462$, $+2.642$] | [$-1.462$, $+2.642$] | [$-1.462$, $+2.642$] | yes |
|  | I628 | S68 | , ImageNet-C Tent, column 2 |  | 20 | 20 | 20 | yes |
|  | I628 | S68 | , ImageNet-C Tent, column 3 |  | 9 | 9 | 9 | yes |
|  | I628 | S68 | , ImageNet-C Tent, column 4 |  | $+6.011$ | $+6.011$ | $+6.011$ | yes |
|  | I628 | S68 | , ImageNet-C Tent, column 5 |  | [$+1.511$, $+10.567$] | [$+1.511$, $+10.567$] | [$+1.511$, $+10.567$] | yes |
|  | I628 | S68 | , ImageNet-C Tent, column 6 |  | [$+0.315$, $+11.708$] | [$+0.315$, $+11.708$] | [$+0.315$, $+11.708$] | yes |
|  | I628 | S68 | , ImageNet-C EATA, column 2 |  | 5 | 5 | 5 | yes |
|  | I628 | S68 | , ImageNet-C EATA, column 3 |  | 9 | 9 | 9 | yes |
|  | I628 | S68 | , ImageNet-C EATA, column 4 |  | $-1.705$ | $-1.705$ | $-1.705$ | yes |
|  | I628 | S68 | , ImageNet-C EATA, column 5 |  | [$-3.379$, $-0.419$] | [$-3.379$, $-0.419$] | [$-3.379$, $-0.419$] | yes |
|  | I628 | S68 | , ImageNet-C EATA, column 6 |  | [$-3.556$, $+0.146$] | [$-3.556$, $+0.146$] | [$-3.556$, $+0.146$] | yes |
|  | I628 | S68 | , ImageNet-C EATA, column 2 |  | 20 | 20 | 20 | yes |
|  | I628 | S68 | , ImageNet-C EATA, column 3 |  | 9 | 9 | 9 | yes |
|  | I628 | S68 | , ImageNet-C EATA, column 4 |  | $-1.659$ | $-1.659$ | $-1.659$ | yes |
|  | I628 | S68 | , ImageNet-C EATA, column 5 |  | [$-3.346$, $-0.260$] | [$-3.346$, $-0.260$] | [$-3.346$, $-0.260$] | yes |
|  | I628 | S68 | , ImageNet-C EATA, column 6 |  | [$-3.613$, $+0.296$] | [$-3.613$, $+0.296$] | [$-3.613$, $+0.296$] | yes |
|  | I628 | S68 | , ImageNet-C SAR, column 2 |  | 5 | 5 | 5 | yes |
|  | I628 | S68 | , ImageNet-C SAR, column 3 |  | 9 | 9 | 9 | yes |
|  | I628 | S68 | , ImageNet-C SAR, column 4 |  | $-1.828$ | $-1.828$ | $-1.828$ | yes |
|  | I628 | S68 | , ImageNet-C SAR, column 5 |  | [$-3.386$, $-0.667$] | [$-3.386$, $-0.667$] | [$-3.386$, $-0.667$] | yes |
|  | I628 | S68 | , ImageNet-C SAR, column 6 |  | [$-3.550$, $-0.106$] | [$-3.550$, $-0.106$] | [$-3.550$, $-0.106$] | yes |
|  | I628 | S68 | , ImageNet-C SAR, column 2 |  | 20 | 20 | 20 | yes |
|  | I628 | S68 | , ImageNet-C SAR, column 3 |  | 9 | 9 | 9 | yes |
|  | I628 | S68 | , ImageNet-C SAR, column 4 |  | $-1.875$ | $-1.875$ | $-1.875$ | yes |
|  | I628 | S68 | , ImageNet-C SAR, column 5 |  | [$-3.402$, $-0.733$] | [$-3.402$, $-0.733$] | [$-3.402$, $-0.733$] | yes |
|  | I628 | S68 | , ImageNet-C SAR, column 6 |  | [$-3.572$, $-0.178$] | [$-3.572$, $-0.178$] | [$-3.572$, $-0.178$] | yes |

### supp/tab_n3.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 5 | I615 | S50 | Table S50, CIFAR-10-C / Nothing (random split), column 1 |  | 90.3 [89.8, 91.3] | 90.3 [89.8, 91.3] | **90.3 [89.6, 91.2]** | yes |
| 5 | I615 | S50 | Table S50, CIFAR-10-C / Nothing (random split), column 2 |  | 90.7 [90.3, 90.9] | 90.7 [90.3, 90.9] | **90.5 [90.3, 90.7]** | yes |
| 5 | I615 | S50 | Table S50, CIFAR-10-C / Nothing (random split), column 3 |  | 64.8 | 64.8 | **65.1** | yes |
| 5 | I615 | S50 | Table S50, CIFAR-10-C / Nothing (random split), column 4 |  | 91.0 | 91.0 | **90.7** | yes |
| 5 | I615 | S50 | Table S50, CIFAR-10-C / Nothing (random split), column 5 |  | 64.8 | 64.8 | **65.0** | yes |
| 6 | I615 | S50 | Table S50, CIFAR-10-C / Stream seed, column 1 |  | 89.9 [88.4, 92.2] | 89.9 [88.4, 92.2] | **89.9 [88.2, 92.2]** | yes |
| 6 | I615 | S50 | Table S50, CIFAR-10-C / Stream seed, column 2 |  | 89.7 [87.5, 91.6] | 89.7 [87.5, 91.6] | **89.7 [87.7, 91.7]** | yes |
| 6 | I615 | S50 | Table S50, CIFAR-10-C / Stream seed, column 3 |  | 65.7 | 65.7 | **65.8** | yes |
| 6 | I615 | S50 | Table S50, CIFAR-10-C / Stream seed, column 4 |  | 89.9 | 89.9 | **89.8** | yes |
| 6 | I615 | S50 | Table S50, CIFAR-10-C / Stream seed, column 5 |  | 65.6 | 65.6 | **65.7** | yes |
| 7 | I615 | S50 | Table S50, CIFAR-10-C / Class-balance protocol, column 1 |  | 89.4 [88.4, 90.3] | 89.4 [88.4, 90.3] | **89.3 [88.2, 90.4]** | yes |
| 7 | I615 | S50 | Table S50, CIFAR-10-C / Class-balance protocol, column 2 |  | 87.6 [85.7, 88.8] | 87.6 [85.7, 88.8] | **87.5 [85.2, 88.8]** | yes |
| 7 | I615 | S50 | Table S50, CIFAR-10-C / Class-balance protocol, column 3 |  | 66.4 | 66.4 | **66.1** | yes |
| 7 | I615 | S50 | Table S50, CIFAR-10-C / Class-balance protocol, column 4 |  | 87.7 | 87.7 | 87.7 | yes |
| 7 | I615 | S50 | Table S50, CIFAR-10-C / Class-balance protocol, column 5 |  | 66.1 | 66.1 | **65.9** | yes |
| 8 | I615 | S50 | Table S50, CIFAR-10-C / Batch size, column 1 |  | 89.8 [86.6, 92.5] | 89.8 [86.6, 92.5] | **89.7 [86.3, 92.3]** | yes |
| 8 | I615 | S50 | Table S50, CIFAR-10-C / Batch size, column 2 |  | 88.2 [82.4, 92.0] | 88.2 [82.4, 92.0] | **88.1 [81.9, 92.3]** | yes |
| 8 | I615 | S50 | Table S50, CIFAR-10-C / Batch size, column 3 |  | 65.3 | 65.3 | **65.1** | yes |
| 8 | I615 | S50 | Table S50, CIFAR-10-C / Batch size, column 4 |  | 84.7 | 84.7 | 84.7 | yes |
| 8 | I615 | S50 | Table S50, CIFAR-10-C / Batch size, column 5 |  | 67.7 | 67.7 | **67.5** | yes |
| 9 | I615 | S50 | Table S50, CIFAR-10-C / Adaptation method, column 1 |  | 88.0 [76.9, 98.2] | 88.0 [76.9, 98.2] | **88.0 [77.1, 98.2]** | yes |
| 9 | I615 | S50 | Table S50, CIFAR-10-C / Adaptation method, column 2 |  | 84.8 [72.6, 94.6] | 84.8 [72.6, 94.6] | **84.6 [72.3, 94.4]** | yes |
| 9 | I615 | S50 | Table S50, CIFAR-10-C / Adaptation method, column 3 |  | 65.5 | 65.5 | 65.5 | yes |
| 9 | I615 | S50 | Table S50, CIFAR-10-C / Adaptation method, column 4 |  | 90.2 | 90.2 | 90.2 | yes |
| 9 | I615 | S50 | Table S50, CIFAR-10-C / Adaptation method, column 5 |  | 43.4 | 43.4 | **43.3** | yes |
| 10 | I615 | S50 | Table S50, CIFAR-10-C / Corruption type, column 1 |  | 77.5 [56.0, 89.9] | 77.5 [56.0, 89.9] | **77.5 [55.9, 90.1]** | yes |
| 10 | I615 | S50 | Table S50, CIFAR-10-C / Corruption type, column 2 |  | 61.3 [37.9, 93.7] | 61.3 [37.9, 93.7] | **62.3 [42.1, 94.1]** | yes |
| 10 | I615 | S50 | Table S50, CIFAR-10-C / Corruption type, column 3 |  | 64.7 | 64.7 | **64.3** | yes |
| 10 | I615 | S50 | Table S50, CIFAR-10-C / Corruption type, column 4 |  | 85.7 | 85.7 | **85.5** | yes |
| 10 | I615 | S50 | Table S50, CIFAR-10-C / Corruption type, column 5 |  | 23.9 | 23.9 | **24.0** | yes |
| 11 | I615 | S50 | Table S50, CIFAR-10-C / Adaptation strength, column 1 |  | 81.9 [68.4, 95.4] | 81.9 [68.4, 95.4] | **82.1 [68.5, 95.6]** | yes |
| 11 | I615 | S50 | Table S50, CIFAR-10-C / Adaptation strength, column 2 |  | 73.6 [52.0, 95.2] | 73.6 [52.0, 95.2] | **74.0 [52.9, 95.2]** | yes |
| 11 | I615 | S50 | Table S50, CIFAR-10-C / Adaptation strength, column 3 |  | 60.7 | 60.7 | **60.4** | yes |
| 11 | I615 | S50 | Table S50, CIFAR-10-C / Adaptation strength, column 4 |  | 95.1 | 95.1 | **95.2** | yes |
| 11 | I615 | S50 | Table S50, CIFAR-10-C / Adaptation strength, column 5 |  | 40.5 | 40.5 | 40.5 | yes |
| 12 | I615 | S50 | Table S50, CIFAR-10-C / Corruption severity, column 1 |  | 31.6 [8.7, 54.5] | 31.6 [8.7, 54.5] | **31.8 [8.7, 55.0]** | yes |
| 12 | I615 | S50 | Table S50, CIFAR-10-C / Corruption severity, column 2 |  | 48.8 [10.0, 87.5] | 48.8 [10.0, 87.5] | **49.8 [10.6, 89.0]** | yes |
| 12 | I615 | S50 | Table S50, CIFAR-10-C / Corruption severity, column 3 |  | 58.7 | 58.7 | **58.5** | yes |
| 12 | I615 | S50 | Table S50, CIFAR-10-C / Corruption severity, column 4 |  | 100.0 | 100.0 | 100.0 | yes |
| 12 | I615 | S50 | Table S50, CIFAR-10-C / Corruption severity, column 5 |  | 0.0 | 0.0 | 0.0 | yes |

### supp/tab_n4.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 3 | I616 | S51 | Table S51, Candidate / Inputs to fitting and calibration, column 1 |  | $R^2$ | $R^2$ | $R^2$ | yes |
| 3 | I616 | S51 | Table S51, Candidate / Inputs to fitting and calibration, column 2 |  | Mean $\varepsilon$ | Mean $\varepsilon$ | Mean $\varepsilon$ | yes |
| 3 | I616 | S51 | Table S51, Candidate / Inputs to fitting and calibration, column 3 |  | Inclusion (\%) | Inclusion (\%) | Inclusion (\%) | yes |
| 3 | I616 | S51 | Table S51, Candidate / Inputs to fitting and calibration, column 4 |  | A/F/U | A/F/U | A/F/U | yes |
| 3 | I616 | S51 | Table S51, Candidate / Inputs to fitting and calibration, column 5 |  | Wrong | Wrong | Wrong | yes |
| 3 | I616 | S51 | Table S51, Candidate / Inputs to fitting and calibration, column 6 |  | Regret (pp) | Regret (pp) | Regret (pp) | yes |
| 5 | I616 | S51 | Table S51, Tent / Recorded features and benefits, column 1 |  | +0.992 | +0.992 | +0.992 | yes |
| 5 | I616 | S51 | Table S51, Tent / Recorded features and benefits, column 2 |  | 0.0234 | 0.0234 | **0.0237** | yes |
| 5 | I616 | S51 | Table S51, Tent / Recorded features and benefits, column 3 |  | 90.4 | 90.4 | **90.6** | yes |
| 5 | I616 | S51 | Table S51, Tent / Recorded features and benefits, column 4 |  | 1094/333/733 | 1094/333/733 | **1093/326/741** | yes |
| 5 | I616 | S51 | Table S51, Tent / Recorded features and benefits, column 5 |  | 0.0 | 0.0 | **1.0** | yes |
| 5 | I616 | S51 | Table S51, Tent / Recorded features and benefits, column 6 |  | 0.18 | 0.18 | 0.18 | yes |
| 6 | I616 | S51 | Table S51, Tent / Benefits permuted, column 1 |  | -0.157 | -0.157 | **-0.158** | yes |
| 6 | I616 | S51 | Table S51, Tent / Benefits permuted, column 2 |  | 0.2848 | 0.2848 | **0.2845** | yes |
| 6 | I616 | S51 | Table S51, Tent / Benefits permuted, column 3 |  | 91.0 | 91.0 | **91.1** | yes |
| 6 | I616 | S51 | Table S51, Tent / Benefits permuted, column 4 |  | 41/0/2119 | 41/0/2119 | **40/0/2120** | yes |
| 6 | I616 | S51 | Table S51, Tent / Benefits permuted, column 5 |  | 15.3 | 15.3 | **15.4** | yes |
| 6 | I616 | S51 | Table S51, Tent / Benefits permuted, column 6 |  | 12.11 | 12.11 | **12.14** | yes |
| 7 | I616 | S51 | Table S51, Tent / Features replaced by noise, column 1 |  | -0.180 | -0.180 | **-0.176** | yes |
| 7 | I616 | S51 | Table S51, Tent / Features replaced by noise, column 2 |  | 0.2814 | 0.2814 | **0.2818** | yes |
| 7 | I616 | S51 | Table S51, Tent / Features replaced by noise, column 3 |  | 90.3 | 90.3 | **90.4** | yes |
| 7 | I616 | S51 | Table S51, Tent / Features replaced by noise, column 4 |  | 48/0/2112 | 48/0/2112 | **50/0/2110** | yes |
| 7 | I616 | S51 | Table S51, Tent / Features replaced by noise, column 5 |  | 15.0 | 15.0 | **16.1** | yes |
| 7 | I616 | S51 | Table S51, Tent / Features replaced by noise, column 6 |  | 12.12 | 12.12 | **12.13** | yes |
| 8 | I616 | S51 | Table S51, Tent / Features plus 11 noise columns, column 1 |  | +0.991 | +0.991 | +0.991 | yes |
| 8 | I616 | S51 | Table S51, Tent / Features plus 11 noise columns, column 2 |  | 0.0245 | 0.0245 | **0.0244** | yes |
| 8 | I616 | S51 | Table S51, Tent / Features plus 11 noise columns, column 3 |  | 90.9 | 90.9 | **91.0** | yes |
| 8 | I616 | S51 | Table S51, Tent / Features plus 11 noise columns, column 4 |  | 1089/326/745 | 1089/326/745 | **1089/323/748** | yes |
| 8 | I616 | S51 | Table S51, Tent / Features plus 11 noise columns, column 5 |  | 0.7 | 0.7 | **1.5** | yes |
| 8 | I616 | S51 | Table S51, Tent / Features plus 11 noise columns, column 6 |  | 0.19 | 0.19 | 0.19 | yes |
| 10 | I616 | S51 | Table S51, EATA / Recorded features and benefits, column 1 |  | +0.995 | +0.995 | **+0.994** | yes |
| 10 | I616 | S51 | Table S51, EATA / Recorded features and benefits, column 2 |  | 0.0191 | 0.0191 | **0.0197** | yes |
| 10 | I616 | S51 | Table S51, EATA / Recorded features and benefits, column 3 |  | 90.4 | 90.4 | **90.9** | yes |
| 10 | I616 | S51 | Table S51, EATA / Recorded features and benefits, column 4 |  | 1208/120/832 | 1208/120/832 | **1199/107/854** | yes |
| 10 | I616 | S51 | Table S51, EATA / Recorded features and benefits, column 5 |  | 1.0 | 1.0 | **2.0** | yes |
| 10 | I616 | S51 | Table S51, EATA / Recorded features and benefits, column 6 |  | 0.16 | 0.16 | **0.17** | yes |
| 11 | I616 | S51 | Table S51, EATA / Benefits permuted, column 1 |  | -0.178 | -0.178 | **-0.182** | yes |
| 11 | I616 | S51 | Table S51, EATA / Benefits permuted, column 2 |  | 0.2885 | 0.2885 | 0.2885 | yes |
| 11 | I616 | S51 | Table S51, EATA / Benefits permuted, column 3 |  | 90.8 | 90.8 | **90.7** | yes |
| 11 | I616 | S51 | Table S51, EATA / Benefits permuted, column 4 |  | 60/0/2100 | 60/0/2100 | **62/0/2098** | yes |
| 11 | I616 | S51 | Table S51, EATA / Benefits permuted, column 5 |  | 20.2 | 20.2 | **21.7** | yes |
| 11 | I616 | S51 | Table S51, EATA / Benefits permuted, column 6 |  | 12.73 | 12.73 | **12.71** | yes |
| 12 | I616 | S51 | Table S51, EATA / Features replaced by noise, column 1 |  | -0.187 | -0.187 | **-0.186** | yes |
| 12 | I616 | S51 | Table S51, EATA / Features replaced by noise, column 2 |  | 0.2816 | 0.2816 | **0.2804** | yes |
| 12 | I616 | S51 | Table S51, EATA / Features replaced by noise, column 3 |  | 90.1 | 90.1 | **90.0** | yes |
| 12 | I616 | S51 | Table S51, EATA / Features replaced by noise, column 4 |  | 67/0/2093 | 67/0/2093 | **72/0/2088** | yes |
| 12 | I616 | S51 | Table S51, EATA / Features replaced by noise, column 5 |  | 18.3 | 18.3 | **19.9** | yes |
| 12 | I616 | S51 | Table S51, EATA / Features replaced by noise, column 6 |  | 12.75 | 12.75 | **12.72** | yes |
| 13 | I616 | S51 | Table S51, EATA / Features plus 11 noise columns, column 1 |  | +0.994 | +0.994 | +0.994 | yes |
| 13 | I616 | S51 | Table S51, EATA / Features plus 11 noise columns, column 2 |  | 0.0199 | 0.0199 | **0.0202** | yes |
| 13 | I616 | S51 | Table S51, EATA / Features plus 11 noise columns, column 3 |  | 90.7 | 90.7 | **90.8** | yes |
| 13 | I616 | S51 | Table S51, EATA / Features plus 11 noise columns, column 4 |  | 1203/111/846 | 1203/111/846 | **1202/102/856** | yes |
| 13 | I616 | S51 | Table S51, EATA / Features plus 11 noise columns, column 5 |  | 0.9 | 0.9 | 0.9 | yes |
| 13 | I616 | S51 | Table S51, EATA / Features plus 11 noise columns, column 6 |  | 0.16 | 0.16 | **0.17** | yes |
| 15 | I616 | S51 | Table S51, SAR / Recorded features and benefits, column 1 |  | +0.997 | +0.997 | +0.997 | yes |
| 15 | I616 | S51 | Table S51, SAR / Recorded features and benefits, column 2 |  | 0.0140 | 0.0140 | 0.0140 | yes |
| 15 | I616 | S51 | Table S51, SAR / Recorded features and benefits, column 3 |  | 89.7 | 89.7 | **89.9** | yes |
| 15 | I616 | S51 | Table S51, SAR / Recorded features and benefits, column 4 |  | 1427/0/733 | 1427/0/733 | **1432/0/728** | yes |
| 15 | I616 | S51 | Table S51, SAR / Recorded features and benefits, column 5 |  | 1.0 | 1.0 | 1.0 | yes |
| 15 | I616 | S51 | Table S51, SAR / Recorded features and benefits, column 6 |  | 0.17 | 0.17 | **0.16** | yes |
| 16 | I616 | S51 | Table S51, SAR / Benefits permuted, column 1 |  | -0.161 | -0.161 | **-0.156** | yes |
| 16 | I616 | S51 | Table S51, SAR / Benefits permuted, column 2 |  | 0.2932 | 0.2932 | **0.2939** | yes |
| 16 | I616 | S51 | Table S51, SAR / Benefits permuted, column 3 |  | 91.2 | 91.2 | **91.4** | yes |
| 16 | I616 | S51 | Table S51, SAR / Benefits permuted, column 4 |  | 74/0/2086 | 74/0/2086 | **71/0/2089** | yes |
| 16 | I616 | S51 | Table S51, SAR / Benefits permuted, column 5 |  | 12.3 | 12.3 | **11.4** | yes |
| 16 | I616 | S51 | Table S51, SAR / Benefits permuted, column 6 |  | 13.44 | 13.44 | **13.45** | yes |
| 17 | I616 | S51 | Table S51, SAR / Features replaced by noise, column 1 |  | -0.186 | -0.186 | **-0.185** | yes |
| 17 | I616 | S51 | Table S51, SAR / Features replaced by noise, column 2 |  | 0.2936 | 0.2936 | 0.2936 | yes |
| 17 | I616 | S51 | Table S51, SAR / Features replaced by noise, column 3 |  | 90.8 | 90.8 | **90.7** | yes |
| 17 | I616 | S51 | Table S51, SAR / Features replaced by noise, column 4 |  | 68/0/2092 | 68/0/2092 | 68/0/2092 | yes |
| 17 | I616 | S51 | Table S51, SAR / Features replaced by noise, column 5 |  | 7.8 | 7.8 | 7.8 | yes |
| 17 | I616 | S51 | Table S51, SAR / Features replaced by noise, column 6 |  | 13.60 | 13.60 | **13.59** | yes |
| 18 | I616 | S51 | Table S51, SAR / Features plus 11 noise columns, column 1 |  | +0.997 | +0.997 | +0.997 | yes |
| 18 | I616 | S51 | Table S51, SAR / Features plus 11 noise columns, column 2 |  | 0.0143 | 0.0143 | **0.0144** | yes |
| 18 | I616 | S51 | Table S51, SAR / Features plus 11 noise columns, column 3 |  | 90.0 | 90.0 | **90.2** | yes |
| 18 | I616 | S51 | Table S51, SAR / Features plus 11 noise columns, column 4 |  | 1420/0/740 | 1420/0/740 | **1416/0/744** | yes |
| 18 | I616 | S51 | Table S51, SAR / Features plus 11 noise columns, column 5 |  | 0.7 | 0.7 | 0.7 | yes |
| 18 | I616 | S51 | Table S51, SAR / Features plus 11 noise columns, column 6 |  | 0.17 | 0.17 | **0.18** | yes |

### supp/tab_n5.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 5 | I617 |  | CIFAR-10-C rows of Table S52, table row 5, column 4 | `CIFAR-10-C & Tent & 1 & 90.8 [87.4, 93.8] & 0.0132 & 0.0293 & 121/0 & 0 / 0 \\` | 90.8 [87.4, 93.8] | 90.8 [87.4, 93.8] | **91.9 [88.7, 94.5]** | yes |
| 5 | I617 |  | CIFAR-10-C rows of Table S52, table row 5, column 5 | `CIFAR-10-C & Tent & 1 & 90.8 [87.4, 93.8] & 0.0132 & 0.0293 & 121/0 & 0 / 0 \\` | 0.0132 | 0.0132 | **0.0125** | yes |
| 5 | I617 |  | CIFAR-10-C rows of Table S52, table row 5, column 6 | `CIFAR-10-C & Tent & 1 & 90.8 [87.4, 93.8] & 0.0132 & 0.0293 & 121/0 & 0 / 0 \\` | 0.0293 | 0.0293 | **0.0295** | yes |
| 5 | I617 |  | CIFAR-10-C rows of Table S52, table row 5, column 7 | `CIFAR-10-C & Tent & 1 & 90.8 [87.4, 93.8] & 0.0132 & 0.0293 & 121/0 & 0 / 0 \\` | 121/0 | 121/0 | **123/0** | yes |
| 5 | I617 |  | CIFAR-10-C rows of Table S52, table row 5, column 8 | `CIFAR-10-C & Tent & 1 & 90.8 [87.4, 93.8] & 0.0132 & 0.0293 & 121/0 & 0 / 0 \\` | 0 / 0 | 0 / 0 | 0 / 0 | yes |
| 6 | I617 |  | CIFAR-10-C rows of Table S52, table row 6, column 4 | `CIFAR-10-C & Tent & 5 & 12.3 [7.1, 17.8] & 0.1987 & 0.0140 & 1003/19 & 4 / 0 \\` | 12.3 [7.1, 17.8] | 12.3 [7.1, 17.8] | **11.6 [6.7, 16.9]** | yes |
| 6 | I617 |  | CIFAR-10-C rows of Table S52, table row 6, column 5 | `CIFAR-10-C & Tent & 5 & 12.3 [7.1, 17.8] & 0.1987 & 0.0140 & 1003/19 & 4 / 0 \\` | 0.1987 | 0.1987 | **0.1978** | yes |
| 6 | I617 |  | CIFAR-10-C rows of Table S52, table row 6, column 6 | `CIFAR-10-C & Tent & 5 & 12.3 [7.1, 17.8] & 0.1987 & 0.0140 & 1003/19 & 4 / 0 \\` | 0.0140 | 0.0140 | **0.0133** | yes |
| 6 | I617 |  | CIFAR-10-C rows of Table S52, table row 6, column 7 | `CIFAR-10-C & Tent & 5 & 12.3 [7.1, 17.8] & 0.1987 & 0.0140 & 1003/19 & 4 / 0 \\` | 1003/19 | 1003/19 | **1005/18** | yes |
| 6 | I617 |  | CIFAR-10-C rows of Table S52, table row 6, column 8 | `CIFAR-10-C & Tent & 5 & 12.3 [7.1, 17.8] & 0.1987 & 0.0140 & 1003/19 & 4 / 0 \\` | 4 / 0 | 4 / 0 | **5 / 0** | yes |
| 7 | I617 |  | CIFAR-10-C rows of Table S52, table row 7, column 4 | `CIFAR-10-C & Tent & pooled & 51.6 [48.6, 54.9] & 0.1059 & 0.0216 & 1124/19 & 4 / 0 \\` | 51.6 [48.6, 54.9] | 51.6 [48.6, 54.9] | **51.7 [48.8, 54.8]** | yes |
| 7 | I617 |  | CIFAR-10-C rows of Table S52, table row 7, column 5 | `CIFAR-10-C & Tent & pooled & 51.6 [48.6, 54.9] & 0.1059 & 0.0216 & 1124/19 & 4 / 0 \\` | 0.1059 | 0.1059 | **0.1052** | yes |
| 7 | I617 |  | CIFAR-10-C rows of Table S52, table row 7, column 6 | `CIFAR-10-C & Tent & pooled & 51.6 [48.6, 54.9] & 0.1059 & 0.0216 & 1124/19 & 4 / 0 \\` | 0.0216 | 0.0216 | **0.0214** | yes |
| 7 | I617 |  | CIFAR-10-C rows of Table S52, table row 7, column 7 | `CIFAR-10-C & Tent & pooled & 51.6 [48.6, 54.9] & 0.1059 & 0.0216 & 1124/19 & 4 / 0 \\` | 1124/19 | 1124/19 | **1128/18** | yes |
| 7 | I617 |  | CIFAR-10-C rows of Table S52, table row 7, column 8 | `CIFAR-10-C & Tent & pooled & 51.6 [48.6, 54.9] & 0.1059 & 0.0216 & 1124/19 & 4 / 0 \\` | 4 / 0 | 4 / 0 | **5 / 0** | yes |
| 8 | I617 |  | CIFAR-10-C rows of Table S52, table row 8, column 4 | `CIFAR-10-C & EATA & 1 & 75.0 [68.7, 80.7] & 0.0173 & 0.0230 & 172/0 & 0 / 0 \\` | 75.0 [68.7, 80.7] | 75.0 [68.7, 80.7] | **83.1 [77.5, 87.9]** | yes |
| 8 | I617 |  | CIFAR-10-C rows of Table S52, table row 8, column 5 | `CIFAR-10-C & EATA & 1 & 75.0 [68.7, 80.7] & 0.0173 & 0.0230 & 172/0 & 0 / 0 \\` | 0.0173 | 0.0173 | **0.0162** | yes |
| 8 | I617 |  | CIFAR-10-C rows of Table S52, table row 8, column 6 | `CIFAR-10-C & EATA & 1 & 75.0 [68.7, 80.7] & 0.0173 & 0.0230 & 172/0 & 0 / 0 \\` | 0.0230 | 0.0230 | **0.0248** | yes |
| 8 | I617 |  | CIFAR-10-C rows of Table S52, table row 8, column 7 | `CIFAR-10-C & EATA & 1 & 75.0 [68.7, 80.7] & 0.0173 & 0.0230 & 172/0 & 0 / 0 \\` | 172/0 | 172/0 | **169/0** | yes |
| 8 | I617 |  | CIFAR-10-C rows of Table S52, table row 8, column 8 | `CIFAR-10-C & EATA & 1 & 75.0 [68.7, 80.7] & 0.0173 & 0.0230 & 172/0 & 0 / 0 \\` | 0 / 0 | 0 / 0 | 0 / 0 | yes |
| 9 | I617 |  | CIFAR-10-C rows of Table S52, table row 9, column 4 | `CIFAR-10-C & EATA & 5 & 9.4 [5.5, 14.0] & 0.2017 & 0.0105 & 1056/3 & 0 / 0 \\` | 9.4 [5.5, 14.0] | 9.4 [5.5, 14.0] | **9.3 [5.4, 13.8]** | yes |
| 9 | I617 |  | CIFAR-10-C rows of Table S52, table row 9, column 5 | `CIFAR-10-C & EATA & 5 & 9.4 [5.5, 14.0] & 0.2017 & 0.0105 & 1056/3 & 0 / 0 \\` | 0.2017 | 0.2017 | 0.2017 | yes |
| 9 | I617 |  | CIFAR-10-C rows of Table S52, table row 9, column 6 | `CIFAR-10-C & EATA & 5 & 9.4 [5.5, 14.0] & 0.2017 & 0.0105 & 1056/3 & 0 / 0 \\` | 0.0105 | 0.0105 | **0.0113** | yes |
| 9 | I617 |  | CIFAR-10-C rows of Table S52, table row 9, column 7 | `CIFAR-10-C & EATA & 5 & 9.4 [5.5, 14.0] & 0.2017 & 0.0105 & 1056/3 & 0 / 0 \\` | 1056/3 | 1056/3 | **1057/5** | yes |
| 9 | I617 |  | CIFAR-10-C rows of Table S52, table row 9, column 8 | `CIFAR-10-C & EATA & 5 & 9.4 [5.5, 14.0] & 0.2017 & 0.0105 & 1056/3 & 0 / 0 \\` | 0 / 0 | 0 / 0 | **1 / 0** | yes |
| 10 | I617 |  | CIFAR-10-C rows of Table S52, table row 10, column 4 | `CIFAR-10-C & EATA & pooled & 42.2 [38.5, 46.0] & 0.1095 & 0.0167 & 1228/3 & 0 / 0 \\` | 42.2 [38.5, 46.0] | 42.2 [38.5, 46.0] | **46.2 [42.7, 49.6]** | yes |
| 10 | I617 |  | CIFAR-10-C rows of Table S52, table row 10, column 5 | `CIFAR-10-C & EATA & pooled & 42.2 [38.5, 46.0] & 0.1095 & 0.0167 & 1228/3 & 0 / 0 \\` | 0.1095 | 0.1095 | **0.1089** | yes |
| 10 | I617 |  | CIFAR-10-C rows of Table S52, table row 10, column 6 | `CIFAR-10-C & EATA & pooled & 42.2 [38.5, 46.0] & 0.1095 & 0.0167 & 1228/3 & 0 / 0 \\` | 0.0167 | 0.0167 | **0.0181** | yes |
| 10 | I617 |  | CIFAR-10-C rows of Table S52, table row 10, column 7 | `CIFAR-10-C & EATA & pooled & 42.2 [38.5, 46.0] & 0.1095 & 0.0167 & 1228/3 & 0 / 0 \\` | 1228/3 | 1228/3 | **1226/5** | yes |
| 10 | I617 |  | CIFAR-10-C rows of Table S52, table row 10, column 8 | `CIFAR-10-C & EATA & pooled & 42.2 [38.5, 46.0] & 0.1095 & 0.0167 & 1228/3 & 0 / 0 \\` | 0 / 0 | 0 / 0 | **1 / 0** | yes |
| 11 | I617 |  | CIFAR-10-C rows of Table S52, table row 11, column 4 | `CIFAR-10-C & SAR & 1 & 16.9 [12.5, 21.1] & 0.0266 & 0.0173 & 1080/0 & 224 / 0 \\` | 16.9 [12.5, 21.1] | 16.9 [12.5, 21.1] | **13.6 [9.3, 18.1]** | yes |
| 11 | I617 |  | CIFAR-10-C rows of Table S52, table row 11, column 5 | `CIFAR-10-C & SAR & 1 & 16.9 [12.5, 21.1] & 0.0266 & 0.0173 & 1080/0 & 224 / 0 \\` | 0.0266 | 0.0266 | **0.0288** | yes |
| 11 | I617 |  | CIFAR-10-C rows of Table S52, table row 11, column 6 | `CIFAR-10-C & SAR & 1 & 16.9 [12.5, 21.1] & 0.0266 & 0.0173 & 1080/0 & 224 / 0 \\` | 0.0173 | 0.0173 | **0.0165** | yes |
| 11 | I617 |  | CIFAR-10-C rows of Table S52, table row 11, column 7 | `CIFAR-10-C & SAR & 1 & 16.9 [12.5, 21.1] & 0.0266 & 0.0173 & 1080/0 & 224 / 0 \\` | 1080/0 | 1080/0 | 1080/0 | yes |
| 11 | I617 |  | CIFAR-10-C rows of Table S52, table row 11, column 8 | `CIFAR-10-C & SAR & 1 & 16.9 [12.5, 21.1] & 0.0266 & 0.0173 & 1080/0 & 224 / 0 \\` | 224 / 0 | 224 / 0 | 224 / 0 | yes |
| 12 | I617 |  | CIFAR-10-C rows of Table S52, table row 12, column 4 | `CIFAR-10-C & SAR & 5 & 4.1 [2.3, 6.2] & 0.2080 & 0.0084 & 1080/0 & 0 / 0 \\` | 4.1 [2.3, 6.2] | 4.1 [2.3, 6.2] | **4.4 [2.4, 6.7]** | yes |
| 12 | I617 |  | CIFAR-10-C rows of Table S52, table row 12, column 5 | `CIFAR-10-C & SAR & 5 & 4.1 [2.3, 6.2] & 0.2080 & 0.0084 & 1080/0 & 0 / 0 \\` | 0.2080 | 0.2080 | **0.2082** | yes |
| 12 | I617 |  | CIFAR-10-C rows of Table S52, table row 12, column 6 | `CIFAR-10-C & SAR & 5 & 4.1 [2.3, 6.2] & 0.2080 & 0.0084 & 1080/0 & 0 / 0 \\` | 0.0084 | 0.0084 | **0.0086** | yes |
| 12 | I617 |  | CIFAR-10-C rows of Table S52, table row 12, column 7 | `CIFAR-10-C & SAR & 5 & 4.1 [2.3, 6.2] & 0.2080 & 0.0084 & 1080/0 & 0 / 0 \\` | 1080/0 | 1080/0 | 1080/0 | yes |
| 12 | I617 |  | CIFAR-10-C rows of Table S52, table row 12, column 8 | `CIFAR-10-C & SAR & 5 & 4.1 [2.3, 6.2] & 0.2080 & 0.0084 & 1080/0 & 0 / 0 \\` | 0 / 0 | 0 / 0 | 0 / 0 | yes |
| 13 | I617 |  | CIFAR-10-C rows of Table S52, table row 13, column 4 | `CIFAR-10-C & SAR & pooled & 10.5 [8.2, 13.1] & 0.1173 & 0.0128 & 2160/0 & 224 / 0 \\` | 10.5 [8.2, 13.1] | 10.5 [8.2, 13.1] | **9.0 [6.6, 11.5]** | yes |
| 13 | I617 |  | CIFAR-10-C rows of Table S52, table row 13, column 5 | `CIFAR-10-C & SAR & pooled & 10.5 [8.2, 13.1] & 0.1173 & 0.0128 & 2160/0 & 224 / 0 \\` | 0.1173 | 0.1173 | **0.1185** | yes |
| 13 | I617 |  | CIFAR-10-C rows of Table S52, table row 13, column 6 | `CIFAR-10-C & SAR & pooled & 10.5 [8.2, 13.1] & 0.1173 & 0.0128 & 2160/0 & 224 / 0 \\` | 0.0128 | 0.0128 | **0.0125** | yes |
| 13 | I617 |  | CIFAR-10-C rows of Table S52, table row 13, column 7 | `CIFAR-10-C & SAR & pooled & 10.5 [8.2, 13.1] & 0.1173 & 0.0128 & 2160/0 & 224 / 0 \\` | 2160/0 | 2160/0 | 2160/0 | yes |
| 13 | I617 |  | CIFAR-10-C rows of Table S52, table row 13, column 8 | `CIFAR-10-C & SAR & pooled & 10.5 [8.2, 13.1] & 0.1173 & 0.0128 & 2160/0 & 224 / 0 \\` | 224 / 0 | 224 / 0 | 224 / 0 | yes |

### supp/tab_n6.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 7 | I618 |  | Table S53, table row 7, column 3 | `In-distribution, six folds$^{\dagger}$ & 6 & 90.3 [88.1, 92.4] & 89.6 [87.2, 91.7] & 89.1 [87.1, 91.1] & 1/144` | 90.3 [88.1, 92.4] | 90.3 [88.1, 92.4] | **90.4 [88.1, 92.5]** | yes |
| 7 | I618 |  | Table S53, table row 7, column 4 | `In-distribution, six folds$^{\dagger}$ & 6 & 90.3 [88.1, 92.4] & 89.6 [87.2, 91.7] & 89.1 [87.1, 91.1] & 1/144` | 89.6 [87.2, 91.7] | 89.6 [87.2, 91.7] | **89.1 [86.6, 91.3]** | yes |
| 7 | I618 |  | Table S53, table row 7, column 5 | `In-distribution, six folds$^{\dagger}$ & 6 & 90.3 [88.1, 92.4] & 89.6 [87.2, 91.7] & 89.1 [87.1, 91.1] & 1/144` | 89.1 [87.1, 91.1] | 89.1 [87.1, 91.1] | **89.1 [87.0, 91.1]** | yes |
| 7 | I618 |  | Table S53, table row 7, column 6 | `In-distribution, six folds$^{\dagger}$ & 6 & 90.3 [88.1, 92.4] & 89.6 [87.2, 91.7] & 89.1 [87.1, 91.1] & 1/144` | 1/1445 | 1/1445 | **1/1439** | yes |
| 7 | I618 |  | Table S53, table row 7, column 7 | `In-distribution, six folds$^{\dagger}$ & 6 & 90.3 [88.1, 92.4] & 89.6 [87.2, 91.7] & 89.1 [87.1, 91.1] & 1/144` | 0/1308 | 0/1308 | **0/1307** | yes |
| 7 | I618 |  | Table S53, table row 7, column 8 | `In-distribution, six folds$^{\dagger}$ & 6 & 90.3 [88.1, 92.4] & 89.6 [87.2, 91.7] & 89.1 [87.1, 91.1] & 1/144` | 1/1454 | 1/1454 | **1/1456** | yes |
| 7 | I618 |  | Table S53, table row 7, column 9 | `In-distribution, six folds$^{\dagger}$ & 6 & 90.3 [88.1, 92.4] & 89.6 [87.2, 91.7] & 89.1 [87.1, 91.1] & 1/144` | 87.1--92.9 | 87.1--92.9 | **88.1--93.2** | yes |
| 7 | I618 |  | Table S53, table row 7, column 10 | `In-distribution, six folds$^{\dagger}$ & 6 & 90.3 [88.1, 92.4] & 89.6 [87.2, 91.7] & 89.1 [87.1, 91.1] & 1/144` | 88.2--91.6 | 88.2--91.6 | **88.2--91.0** | yes |
| 7 | I618 |  | Table S53, table row 7, column 11 | `In-distribution, six folds$^{\dagger}$ & 6 & 90.3 [88.1, 92.4] & 89.6 [87.2, 91.7] & 89.1 [87.1, 91.1] & 1/144` | 87.8--90.8 | 87.8--90.8 | **88.0--90.9** | yes |
| 9 | I618 |  | Table S53, table row 9, column 3 | `Stream seed (strict) & 5 & 90.0 [87.7, 92.3] & 90.2 [88.1, 92.2] & 90.4 [88.6, 92.1] & 2/1421 & 3/1294 & 0/144` | 90.0 [87.7, 92.3] | 90.0 [87.7, 92.3] | **90.0 [87.7, 92.2]** | yes |
| 9 | I618 |  | Table S53, table row 9, column 4 | `Stream seed (strict) & 5 & 90.0 [87.7, 92.3] & 90.2 [88.1, 92.2] & 90.4 [88.6, 92.1] & 2/1421 & 3/1294 & 0/144` | 90.2 [88.1, 92.2] | 90.2 [88.1, 92.2] | **90.6 [88.5, 92.5]** | yes |
| 9 | I618 |  | Table S53, table row 9, column 5 | `Stream seed (strict) & 5 & 90.0 [87.7, 92.3] & 90.2 [88.1, 92.2] & 90.4 [88.6, 92.1] & 2/1421 & 3/1294 & 0/144` | 90.4 [88.6, 92.1] | 90.4 [88.6, 92.1] | **90.6 [88.8, 92.4]** | yes |
| 9 | I618 |  | Table S53, table row 9, column 6 | `Stream seed (strict) & 5 & 90.0 [87.7, 92.3] & 90.2 [88.1, 92.2] & 90.4 [88.6, 92.1] & 2/1421 & 3/1294 & 0/144` | 2/1421 | 2/1421 | **2/1419** | yes |
| 9 | I618 |  | Table S53, table row 9, column 7 | `Stream seed (strict) & 5 & 90.0 [87.7, 92.3] & 90.2 [88.1, 92.2] & 90.4 [88.6, 92.1] & 2/1421 & 3/1294 & 0/144` | 3/1294 | 3/1294 | **1/1300** | yes |
| 9 | I618 |  | Table S53, table row 9, column 8 | `Stream seed (strict) & 5 & 90.0 [87.7, 92.3] & 90.2 [88.1, 92.2] & 90.4 [88.6, 92.1] & 2/1421 & 3/1294 & 0/144` | 0/1441 | 0/1441 | **0/1444** | yes |
| 9 | I618 |  | Table S53, table row 9, column 9 | `Stream seed (strict) & 5 & 90.0 [87.7, 92.3] & 90.2 [88.1, 92.2] & 90.4 [88.6, 92.1] & 2/1421 & 3/1294 & 0/144` | 88.2--91.1 | 88.2--91.1 | **88.5--91.1** | yes |
| 9 | I618 |  | Table S53, table row 9, column 10 | `Stream seed (strict) & 5 & 90.0 [87.7, 92.3] & 90.2 [88.1, 92.2] & 90.4 [88.6, 92.1] & 2/1421 & 3/1294 & 0/144` | 88.6--91.3 | 88.6--91.3 | **88.1--91.0** | yes |
| 9 | I618 |  | Table S53, table row 9, column 11 | `Stream seed (strict) & 5 & 90.0 [87.7, 92.3] & 90.2 [88.1, 92.2] & 90.4 [88.6, 92.1] & 2/1421 & 3/1294 & 0/144` | 89.0--90.7 | 89.0--90.7 | **88.5--90.8** | yes |
| 10 | I618 |  | Table S53, table row 10, column 3 | `Replicate (strict) & 2 & 89.5 [87.4, 91.4] & 89.4 [87.1, 91.4] & 90.9 [89.3, 92.4] & 3/1404 & 2/1315 & 0/1452 ` | 89.5 [87.4, 91.4] | 89.5 [87.4, 91.4] | **89.7 [87.6, 91.7]** | yes |
| 10 | I618 |  | Table S53, table row 10, column 4 | `Replicate (strict) & 2 & 89.5 [87.4, 91.4] & 89.4 [87.1, 91.4] & 90.9 [89.3, 92.4] & 3/1404 & 2/1315 & 0/1452 ` | 89.4 [87.1, 91.4] | 89.4 [87.1, 91.4] | **89.1 [86.9, 91.2]** | yes |
| 10 | I618 |  | Table S53, table row 10, column 5 | `Replicate (strict) & 2 & 89.5 [87.4, 91.4] & 89.4 [87.1, 91.4] & 90.9 [89.3, 92.4] & 3/1404 & 2/1315 & 0/1452 ` | 90.9 [89.3, 92.4] | 90.9 [89.3, 92.4] | **91.1 [89.5, 92.5]** | yes |
| 10 | I618 |  | Table S53, table row 10, column 6 | `Replicate (strict) & 2 & 89.5 [87.4, 91.4] & 89.4 [87.1, 91.4] & 90.9 [89.3, 92.4] & 3/1404 & 2/1315 & 0/1452 ` | 3/1404 | 3/1404 | **1/1394** | yes |
| 10 | I618 |  | Table S53, table row 10, column 7 | `Replicate (strict) & 2 & 89.5 [87.4, 91.4] & 89.4 [87.1, 91.4] & 90.9 [89.3, 92.4] & 3/1404 & 2/1315 & 0/1452 ` | 2/1315 | 2/1315 | **1/1303** | yes |
| 10 | I618 |  | Table S53, table row 10, column 8 | `Replicate (strict) & 2 & 89.5 [87.4, 91.4] & 89.4 [87.1, 91.4] & 90.9 [89.3, 92.4] & 3/1404 & 2/1315 & 0/1452 ` | 0/1452 | 0/1452 | 0/1452 | yes |
| 10 | I618 |  | Table S53, table row 10, column 9 | `Replicate (strict) & 2 & 89.5 [87.4, 91.4] & 89.4 [87.1, 91.4] & 90.9 [89.3, 92.4] & 3/1404 & 2/1315 & 0/1452 ` | 88.3--91.7 | 88.3--91.7 | **88.6--91.7** | yes |
| 10 | I618 |  | Table S53, table row 10, column 10 | `Replicate (strict) & 2 & 89.5 [87.4, 91.4] & 89.4 [87.1, 91.4] & 90.9 [89.3, 92.4] & 3/1404 & 2/1315 & 0/1452 ` | 88.6--91.5 | 88.6--91.5 | **88.1--91.9** | yes |
| 10 | I618 |  | Table S53, table row 10, column 11 | `Replicate (strict) & 2 & 89.5 [87.4, 91.4] & 89.4 [87.1, 91.4] & 90.9 [89.3, 92.4] & 3/1404 & 2/1315 & 0/1452 ` | 89.2--92.0 | 89.2--92.0 | **89.2--91.9** | yes |
| 11 | I618 |  | Table S53, table row 11, column 3 | `Class-balance protocol & 3 & 89.1 [86.7, 91.3] & 88.4 [86.0, 90.5] & 89.7 [88.0, 91.4] & 1/1395 & 2/1308 & 1/1` | 89.1 [86.7, 91.3] | 89.1 [86.7, 91.3] | **88.1 [85.6, 90.4]** | yes |
| 11 | I618 |  | Table S53, table row 11, column 4 | `Class-balance protocol & 3 & 89.1 [86.7, 91.3] & 88.4 [86.0, 90.5] & 89.7 [88.0, 91.4] & 1/1395 & 2/1308 & 1/1` | 88.4 [86.0, 90.5] | 88.4 [86.0, 90.5] | **88.8 [86.6, 91.0]** | yes |
| 11 | I618 |  | Table S53, table row 11, column 5 | `Class-balance protocol & 3 & 89.1 [86.7, 91.3] & 88.4 [86.0, 90.5] & 89.7 [88.0, 91.4] & 1/1395 & 2/1308 & 1/1` | 89.7 [88.0, 91.4] | 89.7 [88.0, 91.4] | **89.8 [88.1, 91.5]** | yes |
| 11 | I618 |  | Table S53, table row 11, column 6 | `Class-balance protocol & 3 & 89.1 [86.7, 91.3] & 88.4 [86.0, 90.5] & 89.7 [88.0, 91.4] & 1/1395 & 2/1308 & 1/1` | 1/1395 | 1/1395 | **2/1431** | yes |
| 11 | I618 |  | Table S53, table row 11, column 7 | `Class-balance protocol & 3 & 89.1 [86.7, 91.3] & 88.4 [86.0, 90.5] & 89.7 [88.0, 91.4] & 1/1395 & 2/1308 & 1/1` | 2/1308 | 2/1308 | **2/1285** | yes |
| 11 | I618 |  | Table S53, table row 11, column 8 | `Class-balance protocol & 3 & 89.1 [86.7, 91.3] & 88.4 [86.0, 90.5] & 89.7 [88.0, 91.4] & 1/1395 & 2/1308 & 1/1` | 1/1460 | 1/1460 | 1/1460 | yes |
| 11 | I618 |  | Table S53, table row 11, column 9 | `Class-balance protocol & 3 & 89.1 [86.7, 91.3] & 88.4 [86.0, 90.5] & 89.7 [88.0, 91.4] & 1/1395 & 2/1308 & 1/1` | 86.6--92.2 | 86.6--92.2 | **86.2--92.5** | yes |
| 11 | I618 |  | Table S53, table row 11, column 10 | `Class-balance protocol & 3 & 89.1 [86.7, 91.3] & 88.4 [86.0, 90.5] & 89.7 [88.0, 91.4] & 1/1395 & 2/1308 & 1/1` | 85.6--92.8 | 85.6--92.8 | **85.8--93.6** | yes |
| 11 | I618 |  | Table S53, table row 11, column 11 | `Class-balance protocol & 3 & 89.1 [86.7, 91.3] & 88.4 [86.0, 90.5] & 89.7 [88.0, 91.4] & 1/1395 & 2/1308 & 1/1` | 86.8--92.2 | 86.8--92.2 | **86.7--92.3** | yes |
| 12 | I618 |  | Table S53, table row 12, column 3 | `Batch regime & 3 & 88.4 [85.6, 91.0] & 86.1 [83.4, 88.7] & 91.4 [89.5, 93.1] & 4/1233 & 3/1180 & 0/1384 & 86.2` | 88.4 [85.6, 91.0] | 88.4 [85.6, 91.0] | **87.4 [84.4, 90.0]** | yes |
| 12 | I618 |  | Table S53, table row 12, column 4 | `Batch regime & 3 & 88.4 [85.6, 91.0] & 86.1 [83.4, 88.7] & 91.4 [89.5, 93.1] & 4/1233 & 3/1180 & 0/1384 & 86.2` | 86.1 [83.4, 88.7] | 86.1 [83.4, 88.7] | **86.9 [84.3, 89.4]** | yes |
| 12 | I618 |  | Table S53, table row 12, column 5 | `Batch regime & 3 & 88.4 [85.6, 91.0] & 86.1 [83.4, 88.7] & 91.4 [89.5, 93.1] & 4/1233 & 3/1180 & 0/1384 & 86.2` | 91.4 [89.5, 93.1] | 91.4 [89.5, 93.1] | **91.2 [89.2, 93.0]** | yes |
| 12 | I618 |  | Table S53, table row 12, column 6 | `Batch regime & 3 & 88.4 [85.6, 91.0] & 86.1 [83.4, 88.7] & 91.4 [89.5, 93.1] & 4/1233 & 3/1180 & 0/1384 & 86.2` | 4/1233 | 4/1233 | **3/1239** | yes |
| 12 | I618 |  | Table S53, table row 12, column 7 | `Batch regime & 3 & 88.4 [85.6, 91.0] & 86.1 [83.4, 88.7] & 91.4 [89.5, 93.1] & 4/1233 & 3/1180 & 0/1384 & 86.2` | 3/1180 | 3/1180 | **2/1175** | yes |
| 12 | I618 |  | Table S53, table row 12, column 8 | `Batch regime & 3 & 88.4 [85.6, 91.0] & 86.1 [83.4, 88.7] & 91.4 [89.5, 93.1] & 4/1233 & 3/1180 & 0/1384 & 86.2` | 0/1384 | 0/1384 | **0/1383** | yes |
| 12 | I618 |  | Table S53, table row 12, column 9 | `Batch regime & 3 & 88.4 [85.6, 91.0] & 86.1 [83.4, 88.7] & 91.4 [89.5, 93.1] & 4/1233 & 3/1180 & 0/1384 & 86.2` | 86.2--91.9 | 86.2--91.9 | **85.9--92.1** | yes |
| 12 | I618 |  | Table S53, table row 12, column 10 | `Batch regime & 3 & 88.4 [85.6, 91.0] & 86.1 [83.4, 88.7] & 91.4 [89.5, 93.1] & 4/1233 & 3/1180 & 0/1384 & 86.2` | 85.1--89.1 | 85.1--89.1 | **85.0--89.2** | yes |
| 12 | I618 |  | Table S53, table row 12, column 11 | `Batch regime & 3 & 88.4 [85.6, 91.0] & 86.1 [83.4, 88.7] & 91.4 [89.5, 93.1] & 4/1233 & 3/1180 & 0/1384 & 86.2` | 87.7--91.6 | 87.7--91.6 | **87.6--91.6** | yes |
| 13 | I618 |  | Table S53, table row 13, column 3 | `Corruption type & 6 & 60.7 [55.6, 65.8] & 54.4 [48.8, 60.0] & 49.5 [44.0, 55.0] & 1/1408 & 2/1318 & 2/1485 & 6` | 60.7 [55.6, 65.8] | 60.7 [55.6, 65.8] | **61.3 [56.3, 66.3]** | yes |
| 13 | I618 |  | Table S53, table row 13, column 4 | `Corruption type & 6 & 60.7 [55.6, 65.8] & 54.4 [48.8, 60.0] & 49.5 [44.0, 55.0] & 1/1408 & 2/1318 & 2/1485 & 6` | 54.4 [48.8, 60.0] | 54.4 [48.8, 60.0] | **53.9 [48.5, 59.2]** | yes |
| 13 | I618 |  | Table S53, table row 13, column 5 | `Corruption type & 6 & 60.7 [55.6, 65.8] & 54.4 [48.8, 60.0] & 49.5 [44.0, 55.0] & 1/1408 & 2/1318 & 2/1485 & 6` | 49.5 [44.0, 55.0] | 49.5 [44.0, 55.0] | **49.2 [43.7, 54.5]** | yes |
| 13 | I618 |  | Table S53, table row 13, column 6 | `Corruption type & 6 & 60.7 [55.6, 65.8] & 54.4 [48.8, 60.0] & 49.5 [44.0, 55.0] & 1/1408 & 2/1318 & 2/1485 & 6` | 1/1408 | 1/1408 | **1/1410** | yes |
| 13 | I618 |  | Table S53, table row 13, column 7 | `Corruption type & 6 & 60.7 [55.6, 65.8] & 54.4 [48.8, 60.0] & 49.5 [44.0, 55.0] & 1/1408 & 2/1318 & 2/1485 & 6` | 2/1318 | 2/1318 | **2/1312** | yes |
| 13 | I618 |  | Table S53, table row 13, column 8 | `Corruption type & 6 & 60.7 [55.6, 65.8] & 54.4 [48.8, 60.0] & 49.5 [44.0, 55.0] & 1/1408 & 2/1318 & 2/1485 & 6` | 2/1485 | 2/1485 | **1/1484** | yes |
| 13 | I618 |  | Table S53, table row 13, column 9 | `Corruption type & 6 & 60.7 [55.6, 65.8] & 54.4 [48.8, 60.0] & 49.5 [44.0, 55.0] & 1/1408 & 2/1318 & 2/1485 & 6` | 60.4--69.7 | 60.4--69.7 | **59.6--70.5** | yes |
| 13 | I618 |  | Table S53, table row 13, column 10 | `Corruption type & 6 & 60.7 [55.6, 65.8] & 54.4 [48.8, 60.0] & 49.5 [44.0, 55.0] & 1/1408 & 2/1318 & 2/1485 & 6` | 52.7--65.9 | 52.7--65.9 | **53.8--65.2** | yes |
| 13 | I618 |  | Table S53, table row 13, column 11 | `Corruption type & 6 & 60.7 [55.6, 65.8] & 54.4 [48.8, 60.0] & 49.5 [44.0, 55.0] & 1/1408 & 2/1318 & 2/1485 & 6` | 43.1--58.8 | 43.1--58.8 | **42.5--60.4** | yes |
| 14 | I618 |  | Table S53, table row 14, column 3 | `Adaptation strength & 2 & 38.9 [35.3, 42.6] & 66.2 [62.7, 69.5] & 89.0 [87.0, 90.7] & 109/1220 & 20/1296 & 2/1` | 38.9 [35.3, 42.6] | 38.9 [35.3, 42.6] | **35.1 [31.5, 38.7]** | yes |
| 14 | I618 |  | Table S53, table row 14, column 4 | `Adaptation strength & 2 & 38.9 [35.3, 42.6] & 66.2 [62.7, 69.5] & 89.0 [87.0, 90.7] & 109/1220 & 20/1296 & 2/1` | 66.2 [62.7, 69.5] | 66.2 [62.7, 69.5] | **67.0 [63.3, 70.3]** | yes |
| 14 | I618 |  | Table S53, table row 14, column 5 | `Adaptation strength & 2 & 38.9 [35.3, 42.6] & 66.2 [62.7, 69.5] & 89.0 [87.0, 90.7] & 109/1220 & 20/1296 & 2/1` | 89.0 [87.0, 90.7] | 89.0 [87.0, 90.7] | **89.3 [87.3, 91.1]** | yes |
| 14 | I618 |  | Table S53, table row 14, column 6 | `Adaptation strength & 2 & 38.9 [35.3, 42.6] & 66.2 [62.7, 69.5] & 89.0 [87.0, 90.7] & 109/1220 & 20/1296 & 2/1` | 109/1220 | 109/1220 | **101/1220** | yes |
| 14 | I618 |  | Table S53, table row 14, column 7 | `Adaptation strength & 2 & 38.9 [35.3, 42.6] & 66.2 [62.7, 69.5] & 89.0 [87.0, 90.7] & 109/1220 & 20/1296 & 2/1` | 20/1296 | 20/1296 | **27/1300** | yes |
| 14 | I618 |  | Table S53, table row 14, column 8 | `Adaptation strength & 2 & 38.9 [35.3, 42.6] & 66.2 [62.7, 69.5] & 89.0 [87.0, 90.7] & 109/1220 & 20/1296 & 2/1` | 2/1467 | 2/1467 | **1/1463** | yes |
| 14 | I618 |  | Table S53, table row 14, column 9 | `Adaptation strength & 2 & 38.9 [35.3, 42.6] & 66.2 [62.7, 69.5] & 89.0 [87.0, 90.7] & 109/1220 & 20/1296 & 2/1` | 30.9--49.4 | 30.9--49.4 | **30.3--50.2** | yes |
| 14 | I618 |  | Table S53, table row 14, column 10 | `Adaptation strength & 2 & 38.9 [35.3, 42.6] & 66.2 [62.7, 69.5] & 89.0 [87.0, 90.7] & 109/1220 & 20/1296 & 2/1` | 62.6--79.4 | 62.6--79.4 | **62.8--77.5** | yes |
| 14 | I618 |  | Table S53, table row 14, column 11 | `Adaptation strength & 2 & 38.9 [35.3, 42.6] & 66.2 [62.7, 69.5] & 89.0 [87.0, 90.7] & 109/1220 & 20/1296 & 2/1` | 86.0--91.9 | 86.0--91.9 | **86.2--91.6** | yes |
| 15 | I618 |  | Table S53, table row 15, column 3 | `Severity & 2 & 51.6 [48.6, 54.9] & 42.2 [38.5, 46.0] & 10.5 [8.2, 13.1] & 4/1143 & 0/1231 & 224/2160 & 44.3--5` | 51.6 [48.6, 54.9] | 51.6 [48.6, 54.9] | **51.7 [48.8, 54.8]** | yes |
| 15 | I618 |  | Table S53, table row 15, column 4 | `Severity & 2 & 51.6 [48.6, 54.9] & 42.2 [38.5, 46.0] & 10.5 [8.2, 13.1] & 4/1143 & 0/1231 & 224/2160 & 44.3--5` | 42.2 [38.5, 46.0] | 42.2 [38.5, 46.0] | **46.2 [42.7, 49.6]** | yes |
| 15 | I618 |  | Table S53, table row 15, column 5 | `Severity & 2 & 51.6 [48.6, 54.9] & 42.2 [38.5, 46.0] & 10.5 [8.2, 13.1] & 4/1143 & 0/1231 & 224/2160 & 44.3--5` | 10.5 [8.2, 13.1] | 10.5 [8.2, 13.1] | **9.0 [6.6, 11.5]** | yes |
| 15 | I618 |  | Table S53, table row 15, column 6 | `Severity & 2 & 51.6 [48.6, 54.9] & 42.2 [38.5, 46.0] & 10.5 [8.2, 13.1] & 4/1143 & 0/1231 & 224/2160 & 44.3--5` | 4/1143 | 4/1143 | **5/1146** | yes |
| 15 | I618 |  | Table S53, table row 15, column 7 | `Severity & 2 & 51.6 [48.6, 54.9] & 42.2 [38.5, 46.0] & 10.5 [8.2, 13.1] & 4/1143 & 0/1231 & 224/2160 & 44.3--5` | 0/1231 | 0/1231 | **1/1231** | yes |
| 15 | I618 |  | Table S53, table row 15, column 8 | `Severity & 2 & 51.6 [48.6, 54.9] & 42.2 [38.5, 46.0] & 10.5 [8.2, 13.1] & 4/1143 & 0/1231 & 224/2160 & 44.3--5` | 224/2160 | 224/2160 | 224/2160 | yes |
| 15 | I618 |  | Table S53, table row 15, column 9 | `Severity & 2 & 51.6 [48.6, 54.9] & 42.2 [38.5, 46.0] & 10.5 [8.2, 13.1] & 4/1143 & 0/1231 & 224/2160 & 44.3--5` | 44.3--52.8 | 44.3--52.8 | **45.8--53.4** | yes |
| 15 | I618 |  | Table S53, table row 15, column 10 | `Severity & 2 & 51.6 [48.6, 54.9] & 42.2 [38.5, 46.0] & 10.5 [8.2, 13.1] & 4/1143 & 0/1231 & 224/2160 & 44.3--5` | 21.3--46.2 | 21.3--46.2 | **26.3--49.0** | yes |
| 15 | I618 |  | Table S53, table row 15, column 11 | `Severity & 2 & 51.6 [48.6, 54.9] & 42.2 [38.5, 46.0] & 10.5 [8.2, 13.1] & 4/1143 & 0/1231 & 224/2160 & 44.3--5` | 3.7--9.1 | 3.7--9.1 | **3.8--9.1** | yes |

### supp/tab_n8.tex

| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |
|---|---|---|---|---|---|---|---|---|
| 7 | I619 | S55 | Table S55, \ADAPT{}, tent, Published |  | 1094 | 1094 | 1094 | yes |
| 7 | I619 | S55 | Table S55, \ADAPT{}, tent, 10 seeds |  | 1088--1096 | 1088--1096 | **1085--1095** (held) | yes |
| 7 | I619 | S55 | Table S55, \ADAPT{}, tent, 10 splits |  | 1082--1100 | 1082--1100 | **1085--1105** (held) | yes |
| 7 | I619 | S55 | Table S55, \ADAPT{}, eata, Published |  | 1207 | 1207 | **1199** | yes |
| 7 | I619 | S55 | Table S55, \ADAPT{}, eata, 10 seeds |  | 1197--1207 | 1197--1207 | **1198--1205** (held) | yes |
| 7 | I619 | S55 | Table S55, \ADAPT{}, eata, 10 splits |  | 1208--1236 | 1208--1236 | **1209--1225** (held) | yes |
| 7 | I619 | S55 | Table S55, \ADAPT{}, sar, Published |  | 1430 | 1430 | **1432** | yes |
| 7 | I619 | S55 | Table S55, \ADAPT{}, sar, 10 seeds |  | 1413--1430 | 1413--1430 | **1418--1435** (held) | yes |
| 7 | I619 | S55 | Table S55, \ADAPT{}, sar, 10 splits |  | 1409--1430 | 1409--1430 | **1409--1434** (held) | yes |
| 8 | I619 | S55 | Table S55, \FREEZE{}, tent, Published |  | 334 | 334 | **328** | yes |
| 8 | I619 | S55 | Table S55, \FREEZE{}, tent, 10 seeds |  | 325--334 | 325--334 | **323--335** (held) | yes |
| 8 | I619 | S55 | Table S55, \FREEZE{}, tent, 10 splits |  | 315--337 | 315--337 | **302--336** (held) | yes |
| 8 | I619 | S55 | Table S55, \FREEZE{}, eata, Published |  | 118 | 118 | **107** | yes |
| 8 | I619 | S55 | Table S55, \FREEZE{}, eata, 10 seeds |  | 111--122 | 111--122 | **104--117** (held) | yes |
| 8 | I619 | S55 | Table S55, \FREEZE{}, eata, 10 splits |  | 112--132 | 112--132 | **107--115** (held) | yes |
| 8 | I619 | S55 | Table S55, \FREEZE{}, sar, Published |  | 0 | 0 | 0 | yes |
| 8 | I619 | S55 | Table S55, \FREEZE{}, sar, 10 seeds |  | 0 | 0 | 0 (held) | yes |
| 8 | I619 | S55 | Table S55, \FREEZE{}, sar, 10 splits |  | 0 | 0 | 0 (held) | yes |
| 9 | I619 | S55 | Table S55, False \ADAPT{}, tent, Published |  | 0 | 0 | 0 | yes |
| 9 | I619 | S55 | Table S55, False \ADAPT{}, tent, 10 seeds |  | 0 | 0 | 0 (held) | yes |
| 9 | I619 | S55 | Table S55, False \ADAPT{}, tent, 10 splits |  | 0--1 | 0--1 | **0--2** (held) | yes |
| 9 | I619 | S55 | Table S55, False \ADAPT{}, eata, Published |  | 0 | 0 | 0 | yes |
| 9 | I619 | S55 | Table S55, False \ADAPT{}, eata, 10 seeds |  | 0 | 0 | **0--1** (held) | yes |
| 9 | I619 | S55 | Table S55, False \ADAPT{}, eata, 10 splits |  | 0--1 | 0--1 | **0--2** (held) | yes |
| 9 | I619 | S55 | Table S55, False \ADAPT{}, sar, Published |  | 1 | 1 | 1 | yes |
| 9 | I619 | S55 | Table S55, False \ADAPT{}, sar, 10 seeds |  | 0--1 | 0--1 | 0--1 (held) | yes |
| 9 | I619 | S55 | Table S55, False \ADAPT{}, sar, 10 splits |  | 0--1 | 0--1 | 0--1 (held) | yes |
| 10 | I619 | S55 | Table S55, Wrong decisions, tent, Published |  | 0 | 0 | **1** | yes |
| 10 | I619 | S55 | Table S55, Wrong decisions, tent, 10 seeds |  | 0--1 | 0--1 | **2** (held) | yes |
| 10 | I619 | S55 | Table S55, Wrong decisions, tent, 10 splits |  | 0--2 | 0--2 | **0--4** (held) | yes |
| 10 | I619 | S55 | Table S55, Wrong decisions, eata, Published |  | 1 | 1 | 1 | yes |
| 10 | I619 | S55 | Table S55, Wrong decisions, eata, 10 seeds |  | 0--1 | 0--1 | **0--2** (held) | yes |
| 10 | I619 | S55 | Table S55, Wrong decisions, eata, 10 splits |  | 0--1 | 0--1 | **0--3** (held) | yes |
| 10 | I619 | S55 | Table S55, Wrong decisions, sar, Published |  | 1 | 1 | 1 | yes |
| 10 | I619 | S55 | Table S55, Wrong decisions, sar, 10 seeds |  | 0--1 | 0--1 | 0--1 (held) | yes |
| 10 | I619 | S55 | Table S55, Wrong decisions, sar, 10 splits |  | 0--1 | 0--1 | 0--1 (held) | yes |
| 11 | I619 | S55 | Table S55, Regret (pp), tent, Published |  | 0.179 | 0.179 | **0.181** | yes |
| 11 | I619 | S55 | Table S55, Regret (pp), tent, 10 seeds |  | 0.176--0.186 | 0.176--0.186 | **0.179--0.193** (held) | yes |
| 11 | I619 | S55 | Table S55, Regret (pp), tent, 10 splits |  | 0.172--0.199 | 0.172--0.199 | **0.170--0.198** (held) | yes |
| 11 | I619 | S55 | Table S55, Regret (pp), eata, Published |  | 0.160 | 0.160 | **0.171** | yes |
| 11 | I619 | S55 | Table S55, Regret (pp), eata, 10 seeds |  | 0.160--0.170 | 0.160--0.170 | **0.163--0.171** (held) | yes |
| 11 | I619 | S55 | Table S55, Regret (pp), eata, 10 splits |  | 0.138--0.165 | 0.138--0.165 | **0.147--0.163** (held) | yes |
| 11 | I619 | S55 | Table S55, Regret (pp), sar, Published |  | 0.166 | 0.166 | **0.164** | yes |
| 11 | I619 | S55 | Table S55, Regret (pp), sar, 10 seeds |  | 0.166--0.177 | 0.166--0.177 | **0.162--0.175** (held) | yes |
| 11 | I619 | S55 | Table S55, Regret (pp), sar, 10 splits |  | 0.166--0.183 | 0.166--0.183 | **0.163--0.184** (held) | yes |
| 12 | I619 | S55 | Table S55, Inclusion (\%), tent, Published |  | 90.5 | 90.5 | **90.9** | yes |
| 12 | I619 | S55 | Table S55, Inclusion (\%), tent, 10 seeds |  | 89.9--90.9 | 89.9--90.9 | **90.4--91.3** (held) | yes |
| 12 | I619 | S55 | Table S55, Inclusion (\%), tent, 10 splits |  | 90.0--91.8 | 90.0--91.8 | **90.3--91.8** (held) | yes |
| 12 | I619 | S55 | Table S55, Inclusion (\%), eata, Published |  | 90.6 | 90.6 | **91.1** | yes |
| 12 | I619 | S55 | Table S55, Inclusion (\%), eata, 10 seeds |  | 90.5--91.2 | 90.5--91.2 | **90.3--91.2** (held) | yes |
| 12 | I619 | S55 | Table S55, Inclusion (\%), eata, 10 splits |  | 88.6--91.2 | 88.6--91.2 | **89.3--90.7** (held) | yes |
| 12 | I619 | S55 | Table S55, Inclusion (\%), sar, Published |  | 89.5 | 89.5 | **89.9** | yes |
| 12 | I619 | S55 | Table S55, Inclusion (\%), sar, 10 seeds |  | 90.1--90.6 | 90.1--90.6 | **89.8--90.6** (held) | yes |
| 12 | I619 | S55 | Table S55, Inclusion (\%), sar, 10 splits |  | 89.5--91.6 | 89.5--91.6 | **89.8--91.9** (held) | yes |
