# Validity review of PROTOCOL_DRAFT.md

27 December 2026. Written before any cell of the study was computed. Section numbers refer to the draft. Two checks were run for this review. One used the images without labels or model outputs (near-copies). The other was arithmetic and simulation. No model was run, no benefit was computed, and no stored ImageNet-R outcome file was opened.

**Verdict.** The core design is sound: the scored type is absent from fitting and calibration, development cells are not reused, and all candidates are reported. The draft should not be locked until objections 1 to 6 are settled. As written, noise alone can make a benchmark "mixed", a single lucky cell can earn "partial success", a simple rule based on the learning-rate setting is missing from the comparison, and one disclosure is inaccurate.

## Must change

### 1. The "mixed" test can be passed by sampling noise (7.2)
B is measured on 400 images. If the two models differ in correctness on 20% of the images, B has a standard deviation of 2.2 points. An update with the same true benefit of +1 point in every cell would then show B < 0 in about 31% of cells; at +2 points, about 17%. Both pass the 15% rule although nothing is harmful. With a true benefit of zero, about 17% of cells fall below -2 points, so a 2-point cut does not solve this either. (The 20% is an assumption; at 10% the first two figures are 24% and 9%.)

**Change 7.2 to:** "For each cell, record n10 (images only the adapted model gets right) and n01 (images only the frozen model gets right). A cell is *clearly helpful* or *clearly harmful* if the one-sided exact binomial test on n10 against n01 gives p <= 0.05 in that direction. A candidate's benchmark is mixed if (i) at least 15% of its cells have B > 0 and at least 15% have B < 0, (ii) at least 10% (29 of 288) are clearly helpful and at least 10% are clearly harmful, and (iii) the clearly helpful cells come from at least 4 types, and so do the clearly harmful cells." Add n10 and n01 to 3.11. If no cell had a true effect, at most about 5% would be expected in each direction.

### 2. "Partial success" is too easy (7.3)
Any primary gap above 1e-9 points qualifies. If always freeze is the better fixed policy, one correct ADAPT on one cell with B = 0.25 points gives a gap of 0.0009 points and the label "partial success", even with intervals across zero and poor inclusion.

**Replace the table in 7.3 with:**

| Verdict | Conditions |
|---|---|
| NOT INFORMATIVE | Not mixed |
| STRONG SUCCESS | Mixed; (a), (b) and (c) hold |
| PARTIAL SUCCESS | Mixed; (a) holds; (b) or (c) fails, and the failed one is named |
| INCONCLUSIVE | Mixed; the primary gap is positive; (a) fails |
| FAILURE | Mixed; the primary gap is zero or negative |

The word "success" then always means lower regret than both fixed policies with both intervals above zero.

### 3. The strongest simple baseline is missing (6.7)
Strength and batch size are set by the operator, who knows them. The project's earlier pooled run on ImageNet-R suggests that harm is concentrated in aggressive SAR and Tent. If so, "adapt when mild, freeze when aggressive" needs no gate. KGA could beat both global fixed policies only by recognising the strength, for example through `update_norm`. A referee will ask this first.

**Add to 6.7:** "Fixed policy per setting: for each candidate, strength and batch size, always adapt on type t if the mean B of the other 11 types in that setting is > 0, otherwise always freeze." Composition is not used, because a user does not observe it. **Add to 6.9 and 8.1:** the gap against this policy with both intervals, and the gaps against both global fixed policies within each strength. **Add to 7.7:** "If KGA's regret is not below that of the per-setting policy, the same sentence that states a success says so."

### 4. The disclosure of what was known is inaccurate (1.6, 7.9)
1.6 says that the author had read "no outcome by rendition type". The scouting note on arXiv:2612.34865, finished before the draft, lists the mean best-of-ten gain for each of the 15 types (from 9.4 points for embroidery to 1.0 for videogame), computed from that paper's public files. These are results by type for another set of updates, on the same images and architecture. The same note also gives this project's results by strength and batch size.

**Replace the last bullet of 1.6 with:** "Before writing this protocol its author had access to: the counts above; their breakdown by strength and batch size; and, from the public files of arXiv:2612.34865, the mean gain of the best of ten updates for each rendition type. No result by type for our three adapters was known. The grid, the two learning rates and the use of rendition types were chosen with this knowledge. The development types follow alphabetical order and were not chosen from it." The author must confirm that the last two sentences are true.

### 5. The development criterion selects for a mixed benchmark, and one option was already tried on these images (5.1 to 5.3)
The criterion picks the learning rate whose share of helpful cells is closest to one half, that is, the setting where a gate has most to gain. This is legitimate on development types, but the draft never says it plainly. Also, S2 (0.004) was already run on ImageNet-R in the earlier smaller run (SAR helped in 6 of 12, Tent in 4 of 12), with all types pooled, so images of the confirmatory types were included. The choice is therefore not informed by development types alone.

**Add to 5.3:** "This rule deliberately seeks a setting with both helpful and harmful cells. The share of helpful cells in the confirmatory grid is therefore a property of the chosen design. It does not estimate how often adaptation helps on ImageNet-R or in use." **Add to 5.1:** "S2 was used before on ImageNet-R with all types pooled (1.6)." The paper must carry the first statement wherever it reports the share of helpful cells.

### 6. The primary radius must be settled by the authors now, and the gate described correctly (6.4, 6.5, open point 1)
The draft leaves this open for the authors. It must be closed before the pilot, not only before the lock, because pilot results could sway it. "The paper's gate unchanged" is also imprecise: the paper's primary results use random cells (D1), where the scored type is represented in calibration. D2 keeps the predictor, the 30% calibration share and the radius rule, but holds the type out.

Recommendation: keep D2 primary. It is closest to the published gate. On stored CIFAR-10-C results it covered 51-65% of cells with 6 types and 82-86% with 15, so the 85% condition is uncertain but attainable. D3 abstains more and had higher regret on all six stored panels. Choosing D3 now would mean choosing the radius that is known to pass the inclusion condition.

**Change 6.5 to begin:** "D2 uses the paper's predictor, calibration share and radius rule. Unlike the paper's primary design, the scored type is absent from calibration. The authors fixed D2 as primary on [date], before the pilot." **Add to 7.8:** "If the D2 and D3 verdicts differ, both are given in the same sentence, D2 first."

## Should change

### 7. Near-copies cross the type boundary (2.2)
Removing byte-identical files is not enough. A label-free search of the 29,893 kept images (256-bit difference hash, at most 12 bits apart, then a mean difference of at most 8 grey levels at 32 x 32 pixels) found 7 pairs between two confirmatory types, 11 between a development and a confirmatory type, and 79 within one type. Some are pixel-identical at that size, for example `n01531178/art_27.jpg` and `n01531178/tattoo_9.jpg`. A few matches are probably false (two pairs join different classes). The scale is far too small to drive a result, but the claim that a type was never seen should be literally true.

**Add 2.2b:** "Before the lock, near-copies are found with a fixed label-free script. For each pair in different types, both images are removed. For each pair within one type, the first path is kept; if the classes differ, both are removed. The counts are reported, and the table in 2.6 and the eligibility rule are recomputed." Put the script's hash in LOCK.json.

### 8. Pools of small types are nearly the same images (3.6, 4.6, 8.3)
Two pools of 400 from one type share about 400/N of their images: about 79% for sticker, 73% for origami, 63% for graphic and 56% for embroidery, against 7% for misc. Replicates and conditions of these types repeat much of the same measurement error, and the three candidates share every pool. The type-level intervals handle the dependence within a type, but cell counts do not measure information.

**Add to 6.8:** "Counts of cells are descriptive. No interval or test treats cells, replicates or candidates as independent." **Add to 6.11:** the mean pairwise pool overlap by type. **Add to 7.7:** "The three candidates share streams and pools, so agreement between them is not independent confirmation."

### 9. Intervals with 12 types are too narrow (6.10)
In a simulation with 12 independent normal type means, the percentile bootstrap covered 90% instead of 95% and Student t 94%. With strongly skewed means (lognormal) they covered 82% and 85%. Here the type means are also linked, because any two gates share 10 of their 11 source types. Requiring both intervals is right but does not remove this.

**Add to 6.10:** "With 12 types both intervals can cover less than 95%. For each gap we also give the number of types with a positive gap, and the smallest and largest gap when one type is left out. If leaving out one type changes the sign of a gap, the text names that type." This is descriptive and changes no verdict.

### 10. Part of B is not adaptation (3.8, 3.10)
The adapted model is scored with statistics from 400 unlabeled pool images, while the frozen model uses stored statistics. An update may "help" only because of the new statistics. In that case the user's better option is to replace the statistics and skip the gradient steps, and always freeze is a weak comparator.

**Change 3.10:** keep a_bn out of every gate and verdict, but **add to 8.1:** "Next to each verdict the paper gives the mean accuracy of always freeze, always adapt, KGA, and statistics replacement alone, on the same cells. If statistics replacement alone is at least as accurate as KGA, the same paragraph says so."

### 11. A success could hide that a simpler rule was better (6.7, 7.7)
The verdict compares KGA only with the fixed policies. On stored CIFAR-10-C results the point rule had lower regret than KGA on every panel, and tuned one-feature thresholds often did as well. The draft shows the tuned thresholds only "for disclosure".

**Add to 7.7:** "Any sentence that reports a success also names every rule of 6.7 with lower regret than KGA, including the point rule and the tuned thresholds, with its number of false ADAPT decisions." List the four thresholds as numbered rules. State that the drift/KL and ATC-style gates and the thresholds use all 264 cells of the other types, while the D2 predictor is fitted on 184.

### 12. The false-ADAPT condition can rest on very few decisions (7.3 b)
Zero false decisions among 5 ADAPT decisions meets the 10% limit and shows little. The conformal argument also does not bound this share; it concerns all cells.

**Change (b) to:** "KGA chooses ADAPT on at least 29 cells (10%), and at most 10% of these decisions are false." **Add:** "The 10% limit is our criterion, not a guarantee of the method." Also report the false ADAPT decisions that are clearly harmful in the sense of 7.2, since a false ADAPT with B = 0 or -0.25 points is mostly noise.

### 13. Stopping and correction rules leave room for choice (9.4, 9.5)
"If the grid cannot be completed" has no definition, and a "code error" could be looked for only after an unwelcome result.

**Change 9.5 to:** "The run continues until all 288 conditions are saved. The fallback to r0 is used only if the run is still incomplete at [date and time, set in LOCK.json]. That decision is made without opening the records." **Change 9.4 to:** "A code error is a difference between the code and this protocol, shown by a test that does not use the results. Both sets of results are reported whichever way they change. If the correction changes a verdict, both verdicts are given."

### 14. The lock cannot be verified by a reader (9.2)
A time written in a local untracked file proves nothing, and the draft correctly says that there is no public pre-registration.

**Add to 9.2:** "Before the first confirmatory cell, the protocol, runner, analysis script and LOCK.json are committed to the local repository, and the commit id is recorded." A deposit with an independent time stamp would be stronger; that is for the authors to decide, since it makes the plan public. Without one, the paper should say "fixed in advance according to our records" and not "pre-registered". The pilot results must be saved with the lock.

## Notes

### 15. Eligibility was set with the counts in view (2.3, 2.4)
The limits of 400 pool images and 10 classes admit all 15 types; the tightest type has 444 images left. They depend on counts only, so no outcome is involved. **Add to 2.4:** "These limits were set after the image counts were known." If objection 7 makes a type ineligible, apply the rule and do not change the limit.

### 16. Non-finite features need explicit code (3.12)
`held_out` and `comparators` in the s7 file do not handle missing values, and the tree model rejects them. **Add to 6.13:** "The tests include an invented record with a non-finite feature and check every rule of 3.12." Also state what the simple gates do on such a cell: serve the frozen model.

### 17. What the study can show (8.3)
Streams pass 10 or 50 times over 32 or 64 images, and single-class streams come from as few as 5 distinct images. This is a stress test on natural images, not a deployment. 8.3 says part of this. **Add the number of passes and the smallest number of distinct images** to that bullet, and use "natural images with constructed streams" in the abstract if the study appears there.

## Checked and found sound
- All 24 cells of the scored type, both replicates included, are absent from fitting and calibration in both designs.
- Pools exclude the condition's own stream images and the whole stream half of the dominant class.
- Replicates of one condition stay together in the D2 split, because `semantic_group` removes the replicate tag.
- The calibration ranks are correct: 73rd of 80 and 239th of 264. The limit of 44 cells is correct for 15% of 288.
- Comparing with the better fixed policy on the same cells favours the comparator, and requiring both gaps to be positive removes the selection problem.
- One-sidedness is checked first and yields no claim.
