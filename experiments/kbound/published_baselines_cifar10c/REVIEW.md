# Review and test record of the published-baselines Colab bundle

28 December 2026. **Verdict: ready for Colab.** All tests below passed on a CPU. Nothing was run on an NVIDIA GPU or in Colab.

## The files

`colab_bundle_baselines.zip`: 42422960 bytes, SHA-256 `1a6ac28050ba132b08290d31bc8d5acb109ce7ac472b15866cbde4f4cb63c760`, 7 parts of at most 6 MiB.

| Part | Bytes | SHA-256 |
|---|---|---|
| `colab_bundle_baselines.zip.part_aa` | 6291456 | `ef59230838144c0ab72cf8d0bd9754e0dda7728db0831d440d523f30ed5776e8` |
| `colab_bundle_baselines.zip.part_ab` | 6291456 | `cb14504a29149d7ea3b16ed4b76aacb294bc891287389333d3aff91e7d6214f5` |
| `colab_bundle_baselines.zip.part_ac` | 6291456 | `ad6973415efc0e210c25b3cadeeb6f1cb5f2eb8071a447802ca7d6ef55930f64` |
| `colab_bundle_baselines.zip.part_ad` | 6291456 | `d16f0405bdbfedc21858cbbe988020aaf65f996a5a2c83f5301681cb5b29da19` |
| `colab_bundle_baselines.zip.part_ae` | 6291456 | `08785a612c818391a7553daa5a41c86f1328203d99f8837e49726320f5c36b29` |
| `colab_bundle_baselines.zip.part_af` | 6291456 | `b502ba6d406f3dd7fd03b52bf37d642513b431c7ce0dfd96413d025d0e66c1bd` |
| `colab_bundle_baselines.zip.part_ag` | 4674224 | `0d27556e2f9c5c51aba44829ea46dc9f345d9dbee526bb6ee2f5ea916a4a7917` |

The zip holds the current `PLAN.md` (SHA-256 `b49d4cb4...`) and `METHODS.md` (`07f99c09...`). The zip made at 02:03 is replaced; do not use a copy of it.

## Differences to the replication bundle

| File | Difference |
|---|---|
| `run_baselines.py` (was `run_replication.py`) | Original checkpoint only. Adds the `scores` field, after `a0`, `a_adapted`, `B` and `Z` are computed. Keeps the image numbers of the clean pool, which the original drew and discarded. Checks that the recomputed accuracy equals the measured one. New `--aetta-passes` (default 10, tests only). The manifest also stores the hashes of `pub_scores.py` and `PLAN.md` and the number of passes. `seconds` keeps its meaning; score time is in `seconds_scores`. |
| `kb_common.py` | One checkpoint. Completeness also looks at the scores. Cell times include the score time. |
| `launch_all.py` | 5 jobs instead of 15. Timing includes the scores and prints their share. The self-test uses stream seeds 1 and 2 and compares the scores too. |
| `package_results.py` | File name; the zip manifest lists scores that are absent, not finite, or never finite. |
| `check_against_saved.py`, `check_data.py` | Wording only. |
| `pub_scores.py`, `test_pub_scores.py` | New. |
| Notebooks, `README_COLAB.md` | Names, 6,480 cells, times, messages about scores. |
| Generator, `kga` code, checkpoint, two reference files | Identical; the build stops if one differs. |

## Findings of the two earlier reviews

The two review reports are not in this folder. This list follows the summary given with the task. Neither review found a runner bug or a formula error.

| Finding | How it was closed |
|---|---|
| `probabilities()` accepted training mode for a frozen model and would have changed its running statistics | Refused with a `ValueError`, by the same check as in `aetta()`. New unit test. Two older tests used that call and now use a model without running statistics. |
| The accuracy check could stop the run for a model with outputs that are not finite | Skipped for such a model only. Finite outputs still stop the run, even for one wrong image. |
| A run could be called COMPLETE with a score missing or never finite | Both now give INCOMPLETE. Single NaN values are counted and reported. The last notebook cell no longer says "Run all" in this case. |
| The time estimate had to include the scores | The measurement already did. The notebook, its printed text and the README now say so, and say that a cell takes clearly longer than in the replication run. |
| Wording of `PLAN.md` and `METHODS.md` | Corrected before this session; not edited here. The build took the current files. |

## Tests

Scripts and logs are in `test_out/`. The model tests used the code unpacked from the final zip, 4 threads, PyTorch 2.5.1.

**Unit tests**

```
33 passed (one dot per test):
.................................                                        [100%]
```

**Model runs and comparisons** (`run_tests.sh`, `compare.py`). `orig...` folders come from the original runner. `original_12` (1 cell) and `orig_tiny12` (2 cells) are its complete records from the earlier session. Tests with 2 dropout passes are marked by `aetta_passes 2`; the two cells run from the zip used the default of 10. The error near the end is wanted: a job may not go on with another number of passes.

```
== zip: gradient guard, then 2 cells with the default settings
PASSED original on CPU: gradients differ from the CPU by 0.1008% (limit 2%); clean accuracy 0.8737 (expected 0.8737)
[original_seed1] 0 of 2 cells already done
[original_seed1] CPU, torch 2.5.1; gradient check passed (difference 0.1008%)
[original_seed1] 2 of 2 cells, 11 cells per hour, time left 0 min
[original_seed1] finished: 2 of 2 cells
== 6 cells (tiny batches, mild and aggressive, three adapters): original runner, then new runner
[original_seed1] 0 of 6 cells already done
[original_seed1] CPU, torch 2.5.1; gradient check passed (difference 0.1008%)
[original_seed1] 3 of 6 cells, 73 cells per hour, time left 2 min
[original_seed1] 6 of 6 cells, 65 cells per hour, time left 0 min
[original_seed1] finished: 6 of 6 cells
[original_seed1] 0 of 6 cells already done
[original_seed1] CPU, torch 2.5.1; gradient check passed (difference 0.1008%)
[original_seed1] 3 of 6 cells, 24 cells per hour, time left 7 min
[original_seed1] 6 of 6 cells, 22 cells per hour, time left 0 min
[original_seed1] finished: 6 of 6 cells
== the first large-batch cell; the original runner's record is from the earlier session (original_12)
[original_seed1] 0 of 1 cells already done
[original_seed1] CPU, torch 2.5.1; gradient check passed (difference 0.1008%)
[original_seed1] 1 of 1 cells, 8 cells per hour, time left 0 min
[original_seed1] finished: 1 of 1 cells
== the same 6 cells again; then killed in the middle and resumed
[original_seed1] 0 of 6 cells already done
[original_seed1] CPU, torch 2.5.1; gradient check passed (difference 0.1008%)
[original_seed1] 3 of 6 cells, 17 cells per hour, time left 10 min
[original_seed1] 6 of 6 cells, 18 cells per hour, time left 0 min
[original_seed1] finished: 6 of 6 cells
killed after        2 cells
[resume] removed one unfinished line left by the interruption
[original_seed1] 2 of 6 cells already done
[original_seed1] CPU, torch 2.5.1; gradient check passed (difference 0.1008%)
[original_seed1] 3 of 6 cells, 18 cells per hour, time left 8 min
[original_seed1] 6 of 6 cells, 20 cells per hour, time left 0 min
[original_seed1] finished: 6 of 6 cells
== a job may not be continued with another number of passes
[original_seed1] 2 of 3 cells already done
ERROR: original_seed1 was started with other files or settings. Use a new results folder.
== comparison
orig6 and new6: 6 common cells (expected 6), standard fields: BIT-IDENTICAL
original_12 and new_large: 1 common cells (expected 1), standard fields: BIT-IDENTICAL
orig_tiny12 and unpacked_run: 2 common cells (expected 2), standard fields: BIT-IDENTICAL
new6 and again6: 6 common cells (expected 6), standard fields and scores: BIT-IDENTICAL
new6 and interrupted6: 6 common cells (expected 6), standard fields and scores: BIT-IDENTICAL
new6 and unpacked_run: 2 common cells (expected 2), standard fields and scores without aetta (2 and 10 passes): BIT-IDENTICAL
orig6: 6 cells, aetta_passes None, mean seconds 50.3, scores 0.0
new6: 6 cells, aetta_passes 2, mean seconds 57.2, scores 104.1
new_large: 1 cells, aetta_passes 2, mean seconds 251.9, scores 189.8
unpacked_run: 2 cells, aetta_passes 10, mean seconds 43.2, scores 289.1
score names: ['ac', 'ac_ts', 'aetta', 'atc_mc', 'atc_mc_ts', 'atc_ne', 'atc_ne_ts', 'cot', 'cot_ts', 'doc', 'doc_ts', 'nuc', 'nuc_t04', 'nuc_ts'] | not finite: 0
ALL COMPARISONS PASSED
== END
```

**Outputs that are not finite** (`nonfinite_check.py`; one adapter broken on purpose)

```
finite outputs, one image wrong: stops: ERROR: the accuracy recomputed from the predictions differs from the measured one (one image). Stop and report this.
outputs not finite: no stop
[original_seed1] 0 of 3 cells already done
[original_seed1] CPU, torch 2.5.1; gradient check passed (difference 0.1008%)
[original_seed1] 3 of 3 cells, 23 cells per hour, time left 0 min
[original_seed1] finished: 3 of 3 cells
broken adapter: record kept, attempts 2 ; its 14 scores are NaN, all others finite
NOT-FINITE CHECKS PASSED
```

**Completeness and packing with made-up records** (`light_checks.py`)

```
-- scores field absent
INCOMPLETE: 6480 of 6480 records.
  original_seed2: 1 without all scores, e.g. gaussian_noise|s1|large_iid|iid|mild|r1|sar
-- one key absent
INCOMPLETE: 6480 of 6480 records.
  original_seed2: 1 without all scores, e.g. gaussian_noise|s1|large_iid|iid|mild|r1|sar
-- f0 absent
INCOMPLETE: 6480 of 6480 records.
  original_seed2: 1 without all scores, e.g. gaussian_noise|s1|large_iid|iid|mild|r1|sar
-- three values not finite
COMPLETE: 6480 of 6480 records.
  original_seed2: score values that are not finite numbers: fa.nuc 2, f0.aetta 1
-- one single NaN
COMPLETE: 6480 of 6480 records.
  original_seed2: score values that are not finite numbers: fa.nuc 1
-- fa.aetta finite in no record of one job
INCOMPLETE: 6480 of 6480 records.
  original_seed2: score values that are not finite numbers: fa.aetta 1296
  original_seed2: 1 score(s) finite in no record, e.g. fa.aetta
-- fa.aetta finite in one record only
COMPLETE: 6480 of 6480 records.
  original_seed2: score values that are not finite numbers: fa.aetta 1295
-- record missing
INCOMPLETE: 6479 of 6480 records.
  original_seed2: 1 missing (first: gaussian_noise|s1|large_iid|iid|mild|r1|sar)
-- record twice
INCOMPLETE: 6480 of 6480 records.
  original_seed2: 1 present twice, e.g. gaussian_noise|s1|large_iid|iid|mild|r1|sar
ALL LIGHT CHECKS PASSED
```

**Last notebook cell with made-up results: complete, one record missing, one score never finite** (`last_cell_check.py`)

```
The browser download did not start: No module named 'google'

FINISHED. All 6480 records are there.
The browser download did not start: No module named 'google'

NOT FINISHED YET: 6479 of 6480 records. Choose Run all to go on.
The browser download did not start: No module named 'google'

Note: 1296 score values are not finite numbers. They are kept and counted in the zip file.
NOT COMPLETE, although every cell was computed: the list above or the monitor cell says what is wrong. Do not choose Run all again.
```

**Joining notebook: twice, then with a damaged part** (`join_check.py`)

```
READY. colab_bundle_baselines.zip was written to test_out/fake_drive and its checksum is right.
Next: open KBound_published_baselines_colab.ipynb in the same folder, choose the GPU, and choose Run all.
READY. colab_bundle_baselines.zip is already in the folder and its checksum is right.
Next: open KBound_published_baselines_colab.ipynb in the same folder, choose the GPU, and choose Run all.
damaged part: STOP. The part colab_bundle_baselines.zip.part_aa is damaged or incomplete. Tell the person who prepared the bundle.
```

**Timing and self-test of the launcher** (`launcher_check.sh`). This used a copy whose default was changed to ONE dropout pass. The 236 hours only show that the line prints. They come from cheap cells on a busy laptop CPU and say nothing about Colab.

```
1
== timing, cheap cells
Measuring one worker ...
Seconds per cell with one worker, scores included (batch size, strength, adapter):
  tiny, mild, tent: 152.63
  tiny, mild, eata: 117.92
  tiny, mild, sar: 122.26
The scores take 63% of this time. They need 11 forward passes for AETTA alone, for every adapted model and once per condition for the frozen one.
1 worker(s): 27 cells per hour
One worker needs 0.0 GB of GPU memory and 3.9 GB of system memory.

WORKERS TO BE USED: 1
(Only cheap cells were measured in this test mode, so no total time is given.)
== timing, printing of the full estimate (same measurement, relabelled as a full one)
Seconds per cell with one worker, scores included (batch size, strength, adapter):
  tiny, mild, tent: 152.63
  tiny, mild, eata: 117.92
  tiny, mild, sar: 122.26
The scores take 63% of this time. They need 11 forward passes for AETTA alone, for every adapted model and once per condition for the frozen one.
1 worker(s): 27 cells per hour
One worker needs 0.0 GB of GPU memory and 3.9 GB of system memory.

WORKERS TO BE USED: 1
EXPECTED TIME FOR THE WHOLE RUN (6480 cells): about 236 hours; for the 6480 cells still to do: about 236 hours.
These hours include the time for the scores. Expect clearly more time per cell than in the replication run.
== self-test
1. Two conditions for each of two stream seeds, two workers ...
[launcher] start original_seed1 (0 of 6 cells done)
[launcher] start original_seed2 (0 of 6 cells done)
[launcher] finished original_seed1
[launcher] finished original_seed2
2. The same job once more: interrupted in the middle, then resumed ...
   interrupted after 2 of 6 cells and resumed: identical records, scores included.
3. Packing the test results ...
SELF-TEST PASSED.
== END
```

**Private names**

```
search in the unpacked bundle and both notebooks for: /Users/ , the home folder name, /Volumes/
no hit
```

Also checked: the zip size, SHA-256 and part list in the manifest and in the joining notebook match the files; all code cells of the main notebook compile; the notebook and the launcher never set the number of passes.

## Not verified

- No GPU and no Colab: speed, memory, repeatability on a GPU, Drive and the image download are untested.
- The time of the whole run is unknown. On this CPU, two cells with tiny batches took 43 s each without and 289 s each for the scores. The share on a GPU will differ; the timing cell measures it.
- Only 7 cells were compared between the two runners: gaussian noise, severity 1, stream seed 1. One had large batches, none had small batches (the middle size).
- The launcher self-test was run with 1 pass, not 10. The main notebook was not run from start to end; only its last cell was.
- The formulas were not checked against the papers again in this session.
