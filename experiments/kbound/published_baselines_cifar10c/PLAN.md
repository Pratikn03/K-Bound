# Comparison with published label-free accuracy estimators on the main CIFAR-10-C panel

Written 28 December 2026, before any cell of this run was computed (section 3 completed the same night, after the
definitions had been checked against the papers and still before any cell). It answers Reviewer 2, comment 4
("more comprehensive comparisons with closely related published methods").

## 1. Why a new run is needed

The saved records of the main panel keep 11 summary numbers per cell. The published estimators need the
model output for every image of the evaluation pool, for the frozen and for the adapted model. These
outputs were never saved, so the cells are computed again and the estimators are evaluated during the run.

## 2. What is computed

- **Panel:** the main CIFAR-10-C grid of the paper, unchanged: 6 corruption types x severities 1 and 5 x
  3 batch sizes x 3 stream compositions x 2 strengths x 2 repeats = 432 conditions, 5 stream seeds,
  adapters Tent, EATA and SAR: **6,480 cells**. Original source checkpoint only.
- **Code:** the generator of the original study, unchanged and checked by SHA-256, called by a copy of the
  runner of the replication study (`experiments/kbound/replication_cifar10c_sources/colab`). The standard
  fields of a record (`a0`, `a_adapted`, `B`, `Z`, `draw_sha`) are produced by the same statements as there.
- **New in a record:** a field `scores` with the estimates of section 3 for the frozen model `f0` and the
  adapted model `fa`, both on the evaluation pool of the cell (2,000 images, the same images on which the
  gate's features `Z` are computed). No label of the evaluation pool is passed to an estimator. One overlap is
  disclosed: about 400 of the 2,000 evaluation images of a cell are corrupted versions of images whose clean
  versions are in the source validation pool, and the labels of that pool set the ATC thresholds, the fitted
  temperature and the source accuracy.
- **Source validation data:** the clean CIFAR-10 test images of the generator's clean pool for the stream
  seed (2,000 class-balanced images, with labels). The source checkpoint was trained on the whole training
  set, so the clean test set is the only labelled source data that it has not seen.
- **Hardware:** an NVIDIA GPU in Colab; the gradient check of the replication study runs before any cell.

## 3. Estimators

Each is our implementation of the published definition; `METHODS.md` gives the formula, the source and
every deviation. For a model `m` and the evaluation pool:

| Key | Method | Estimate for model `m` |
|---|---|---|
| `ac` | Average confidence | mean of the largest softmax value |
| `doc` | Difference of confidences (Guillory et al., 2021) | source accuracy minus (source mean confidence minus target mean confidence) |
| `atc_mc`, `atc_ne` | ATC (Garg et al., 2022), maximum confidence and negative entropy | share of the pool with a score at or above the threshold learned on source validation data for `m` |
| `cot` | COT (Lu et al., 2023) | one minus the optimal-transport cost between the predictions and the source label distribution |
| `nuc` | Nuclear norm (Deng et al., 2023) | normalized nuclear norm of the prediction matrix (a score, not an accuracy) |
| `aetta` | AETTA (Lee et al., 2024) | prediction disagreement under dropout placed after each of the four residual stages, as in the authors' code |

**Temperature.** `ac`, `doc`, `atc_mc`, `atc_ne`, `cot` and `nuc` are each computed twice: from the outputs as they
are (temperature 1), and after temperature scaling fitted on the source validation data of the same model (suffix
`_ts`), which is what the ATC and COT papers use. `nuc` is also computed at the fixed temperature 0.4 of its paper
(`nuc_t04`). **Primary forms, fixed now:** `ac`, `doc`, `atc_mc_ts`, `atc_ne_ts`, `cot_ts`, `nuc_t04`, `aetta`; they
are the forms closest to each paper. The other forms are reported in a second table as a sensitivity check.

Predictions of `f0` are made in evaluation mode and those of `fa` with batch statistics, in blocks of 512
images, exactly as the accuracies `a0` and `a_adapted` are measured. The run stops if the accuracy
recomputed from these predictions differs from `a0` or `a_adapted`.

## 4. Decision rules, fixed now

For an estimator `s` and a cell, `D_s = s(fa) - s(f0)`.

1. **Native rule:** ADAPT if `D_s > 0`, otherwise FREEZE. No labelled shifted data are used (`doc`, ATC, COT and
   the `_ts` forms use labelled source validation data; `ac`, `nuc` and `aetta` use no labels). For `nuc` this rule
   is our heuristic: its paper relates the score to accuracy across test sets of one model, not across two models.
2. **Calibrated rule:** ADAPT if `D_s >= tau`, otherwise FREEZE, with `tau` chosen on labelled calibration cells
   by the threshold search that the paper uses for its tuned gates (`drift_tau` of
   `experiments/kbound/revision_r4_rule_comparison/rule_comparison.py`). It is reported under two fold schemes:
   (a) the folds of that script, which leave out the scored corruption type, and (b) the folds of KGA's own
   cross-fitting, in which the scored type is present. Scheme (b) gives the estimator the labelled resource that
   KGA has; scheme (a) is the harder test and is not passed by KGA in the main panel either.

A cell in which `D_s` is not finite is decided FREEZE under both rules, and the number of such cells is reported.

KGA, the point rule, always adapt and always freeze are evaluated on the same new records. KGA is refitted on them
with the paper's cross-fitting function (`kga.crossfit.controlled_grid_crossfit`) and the settings of the
replication analysis; the stored decisions of the old records are not used.

## 5. What is reported, whatever it shows

Per adapter and rule: regret in percentage points against the per-cell oracle, the number of ADAPT
decisions and the number of false ADAPT decisions (benefit at or below zero), with the paper's interval
over corruption types for the difference to KGA. One table for the supplement and one or two sentences in
the main text. All seven estimators in their primary forms and both rules are reported in the main table of this comparison, and all
other forms in the second table; none is dropped after the results are seen.

Also reported: agreement of `a0`, `a_adapted` and `Z` with the saved records of the original study and,
when they are available, with the records of the replication run on the same checkpoint. The saved Tent and EATA
records of stream seed 0 were made with a software version that computes one gradient wrongly on the Apple GPU,
so differences are expected there.

## 6. Limits stated in advance

- One architecture, one source checkpoint, one benchmark.
- The estimators are our implementations. AETTA is applied to a fixed pool in blocks of 512 images (the blocks in
  which accuracy is measured here), not to a stream in batches of 64, and the pool estimate is the mean over blocks;
  `METHODS.md` lists every difference to the authors' code.
- Source validation data are the clean versions of test images, as is usual for CIFAR-10-C.
- The comparison is retrospective for KGA in the same sense as the main panel.
- AETTA leans toward ADAPT in this use. With dropout switched on, the frozen model normalizes with its stored
  statistics and the adapted model with the statistics of the block, and in a check on the original checkpoint
  the estimate rose when only the normalization changed and accuracy fell slightly. The calibrated rule can
  remove a constant offset only. This is stated wherever the AETTA rows are reported.
- An incomplete run is reported as incomplete; only stream seeds with all 1,296 cells are analysed.

## Entry of 28 December 2026: analysis script

Written after the bundle was uploaded and before any result of the run was available to the author of the script
(`analysis/analyze_baselines.py`, tests in `analysis/test_analyze_baselines.py`). Sections 1 to 6 are unchanged; the script checks
that they are byte for byte those of the bundle. Each point below is a place where the plan leaves a choice open or differs from
the code, with the reading taken.

1. **Direction of the threshold search.** `drift_tau` accepts small values (`score <= tau`), the calibrated rule large ones. The
   function is therefore called unchanged with `-D_s`, and `tau` is minus its result. `tau` is the smallest value of `D_s`
   on the calibration cells for which at most 10% of the cells with `D_s >= tau` have a negative benefit.
2. **Harm in the search and in the count.** `drift_tau` counts benefit below zero; section 5 counts a false ADAPT at benefit at or below zero.
   Both are kept as written. The search uses the stored benefit, as in the paper's gates. The accuracies are 32-bit numbers, so an exact
   tie can be stored as a tiny negative or positive benefit; the number of decisions that would change with benefits in whole images is reported.
3. **No acceptable threshold.** The rule then never adapts in that fold. The number of such folds is reported.
4. **Cells whose `D_s` is not finite** are FREEZE when scored and are left out of calibration.
5. **Calibration cells.** Scheme (a): for each adapter, all cells of the other five types from all analysed stream seeds, as in
   `rule_comparison.py`. This is more labelled cells (1,800) than KGA has for a fold (about 346). Scheme (b): the complement of KGA's score fold within the same
   stream seed, that is, all cells that KGA uses for fitting and for its radius. The folds are checked against the hashes that the cross-fit reports.
6. **Cells with a feature that is not finite.** As in the replication analysis, KGA is fitted without them and keeps the frozen model there
   (ABSTAIN). They calibrate nothing in scheme (b). An estimator still decides them if its own scores are finite.
7. **"The paper's interval".** Percentile bootstrap over the six types, 20,000 replicates, 95%, of the difference rule minus KGA (positive
   favours KGA), pointwise and not adjusted. One random seed per adapter (that of the main panel) for all rules, so that two rules with the same decisions get the same
   interval; the main panel uses another seed for always freeze, and that interval is in `analysis.json` too. A difference is called resolved only if the t interval over the types also excludes
   zero, which is the rule of the revised paper.
8. **Regret and signs** are counted in whole images of the 2,000, as in the replication analysis.
9. **"One table".** The main comparison has 25 rows. It is written in two parts with the same rows: regret and counts, and differences with
   intervals. The second table (other forms) has the same two parts. No row is left out.
10. **"Seven estimators"** are six methods; ATC is counted with its two scores.
11. **Incomplete run.** Section 6 allows an analysis of complete stream seeds. The script stops by default if a cell is missing; with
    `--allow-incomplete` it analyses the stream seeds with all 1,296 cells and marks every output as incomplete.
12. **A score that is finite in no record of a stream seed.** Section 4 would make it FREEZE everywhere, while the packing script calls the run
    incomplete. The script stops, because this points to a failed computation and not to a result. With `--allow-incomplete` it is
    analysed as FREEZE, and marked.
13. **What is accepted as this run.** Every file must agree with the manifest of the zip; the hashes of checkpoint, generator, runner, `pub_scores.py` and
    plan, and the 10 dropout passes, must be those of the bundle; every record must come from an NVIDIA GPU and the planned stream.
14. **Agreement with earlier records** (section 5) is reported by adapter and stream seed. It changes no decision. The records of the replication run
    are now available and are used for this comparison only.
15. **Labels of scheme (a).** Section 4 says that scheme (a) "is not passed by KGA in the main panel either". The outputs say only that KGA is
    calibrated with the scored type present, as in scheme (b), and that scheme (a) is the harder test.
16. **Sentence for the main text.** Section 5 says one or two sentences; the script writes one, and a paragraph for the supplement. Their wording does not
    depend on the outcome; they give the number of comparisons for and against KGA.
17. **Changes after an independent check, same day, still before any result.** Point 13 concerns the files under `records/`. The launcher also packs the
    test cells of its own self-test and timing test (`self_test/`, `timing_test/`); they are checked against the manifest and never analysed. The first version of the
    script refused a zip that holds them. A record file without a session in its `manifest.json` is refused. The rules, folds, counts and intervals were not changed.
