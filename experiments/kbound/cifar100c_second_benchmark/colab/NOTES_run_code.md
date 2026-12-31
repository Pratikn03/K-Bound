# Notes on the run code

28 December 2026. Written before any CIFAR-100-C cell of the run was computed. The binding texts are `../PLAN.md` (record format: section F **and the amendment at the end**) and `../METHODS.md`.
Changed after the review on the same evening (`../REVIEW.md`; last entry of `../PLAN.md`). `README_COLAB.md` is for the person who runs the notebooks.

## 1. What each file does

| File | What it does |
|---|---|
| `kb100_common.py` | names, grid, **the jobs of each session** (`SESSION_JOBS`), settings, files, locks. Standard library only |
| `drive_store.py` | copying to and from Drive; the shared folder `models/` with `READY.json`; the lock of each results folder; free space |
| `check_data.py` | `get` (session A: download, check, keep on Drive), `wait` (sessions B to D: take the archives from Drive), `check` (shapes, labels, fixed SHA-256) |
| `run_core.py` | loads the unchanged generator; device; images; all random draws; listening to a model; forward passes; gradient guard; 16-bit logits; rebuilding a model from its stored weights |
| `source_models.py` | the two networks; VGG-16 with batch normalization is made here |
| `train_source.py` | trains a source model once, writes log and SHA-256; source pass with 20 checkpoints; hashes of all random draws |
| `run_cells.py` | a grid job (R1, R2, R7): Tent, EATA, SAR, block by block; gradient check; comparison with an earlier session (check 4b) |
| `run_extras.py` | the jobs of all other parts: POEM one pass (R1p, R2p, R7p), AETTA from stored weights (R1a, R2a, R7a), clean streams (R3), long streams (R5, R5p, R5x), replay (R6) |
| `poem_adapter.py`, `morpheus_features.py` | POEM; the eight MORPHEUS-style numbers |
| `pub_scores.py` | the six published estimators, an unchanged copy |
| `side_work.py` | helper programs on the processor: five estimators and the MORPHEUS-style numbers |
| `time_test.py` | measures the speed, prints the hours of every job of the session; check 7; a hash of every measured cell |
| `self_test.py` | small rehearsal: interruption, cut copy, second machine, packing |
| `launch_all.py` | all steps of one session; the long run; the monitor |
| `package_results.py` | FINISH: looks into all four results folders and packs what is complete. Needs no GPU and no PyTorch |
| `invented_images.py` | invented images with 100 classes, for rehearsals only |
| `build_code.py` | writes the content of the code zip (with `PLAN.md`, `METHODS.md`, `CIFAR100C_FILE_CHECKSUMS.json` and the generator files) |
| `build_notebooks.py` | writes the five notebooks |
| `test_*.py` | unit tests; not part of the zip |

## 2. The folder on Drive

    kbound_cifar100c/
      cifar100c_code.zip
      data/         the two image archives                      written once by session A
      models/       source models, logs; inside it frozen/, frozen_large/, reference/; READY.json comes last
                                                                written once by session A, then only read
      results_A/ ... results_D/                                 one for each session
      kbound_cifar100c_results.zip, kbound_cifar100c_predictions_<model>.zip      made by FINISH

In the working folder of a machine and in the zips, `frozen/`, `frozen_large/` and `reference/` stand next to `models/`, as in section F.

## 3. The jobs of the sessions

| Session | Jobs, in this order |
|---|---|
| A | R1 seeds 0, 1; R1p seeds 0 to 4; **R5p seeds 2, 3, 4**; R1a seeds 0 to 4; R3 model 1 |
| B | R1 seeds 2, 3; R5 seeds 0 to 4; **R5p seeds 0, 1; R5x seeds 3, 4**; R6 |
| C | R1 seed 4; R2 seed 0; **R5x seeds 0, 1, 2**; R2p; R2a |
| D | R2 seeds 1, 2; R7 seeds 3, 4; R3 model 2; R7p; R7a |

Two things differ from the table in the amendment. POEM at the other five learning rates is a part of its own, R5p, directly after R5 in B and after R1p in A. And R5x is shared between B and C. By the hours of the plan R5p and R5x together take about 5.4 hours in one session, and B is free earlier. The jobs that the amendment does not place are at the end of a list.
A job that needs a grid job of another session (R1a, R2a, R7a) is passed over until that job is finished. At the end the session waits for it at most 30 minutes, then says which job is missing. With `AETTA_IN_GRID = True` a session leaves out its R1a, R2a and R7a jobs.

## 4. What a notebook has to call

First cell: `SESSION = "A"` (to `"D"`), and the settings `SAVE_LOGITS = False`, `AETTA_IN_GRID = False`, `JOBS = []` (empty: all jobs of the session; or run parts like `R1`; or full names like `R1_resnet18_s201_seed0`).
Mount Drive, unpack the code zip into a folder on the machine, then:

    launch_all.py <step> --session A --out WORK --drive DRIVE_FOLDER --data-root DATA [--jobs ...]

1. `begin` (with `--logits` for `SAVE_LOGITS = True`, `--aetta-in-grid` for `AETTA_IN_GRID = True`)
2. `hardware`
3. `prepare`: session A loads the images while it trains, makes the source pass, writes `READY.json`; B to D wait and print one line a minute
4. `guard`, `selftest`, `timing`
5. `start`, then in Python `launch_all.follow(WORK, start_again)` shows the progress; `start_again` is a function that calls `start` once more
6. last cell: `finish` copies the last files and lists the jobs of all sessions; with `--pack` it also packs. Then `drive.flush_and_unmount()`

`--drive` is the whole folder, not the results folder. `begin` must be the first step of every session. Every step may be run again.

FINISH notebook, without a GPU: mount Drive, unpack the code zip, then

    package_results.py --drive DRIVE_FOLDER --work FOLDER [--no-predictions]

**Faster start:** if `CIFAR-100-C.tar` (2.9 GB) and `cifar-100-python.tar.gz` already lie in `data/` on Drive, session A takes them from there and downloads nothing. Their MD5 is checked in any case.

## 5. What changed against the earlier code (the CIFAR-10-C run)

- **Benchmark as a setting:** `cifar100c`, `cifar10c` (local tests), `invented100` (rehearsals).
- **Unit of saving:** a block of 32 conditions. Its files are written first, its line in `blocks.jsonl` last. An unfinished block is computed again as a whole.
- **One worker program.** More did not help in the earlier runs. Speed comes from more sessions.
- **Four sessions.** Each writes only into its own results folder. The lock stops a second session with the same letter.
- **Draws:** session A writes the hashes of all draws of all five stream seeds before any cell. Every job on every machine compares its draws with them.
- **Outputs without a second pass:** a hook keeps the outputs while `acc_on` runs, counts the steps without a reliable image and gives the online predictions. The generator is not changed. A test shows that the adapted weights are the same in every bit with and without the hook.
- **Gradient guard** in two steps, as in section D of the plan.
- **POEM and AETTA are jobs of their own.** AETTA rebuilds each adapted model from the stored weights and first compares its predicted classes with the stored ones, for every model and not only for two conditions. It stops outside the limits of F5. A test shows that the estimates are the same in every bit as those computed inside a grid job.
- **Defaults:** AETTA off inside the grid, 16-bit logits not saved. The five other estimators are still computed from 16-bit logits in memory, so they do not depend on this setting.
- **FINISH** packs complete jobs only, and never mixes two sessions within one job. It compares the hashes of the code files of all grid jobs, and the cells of the timing test between the machines.
- **Removed:** `check_against_saved.py`. There are no saved records for this benchmark.

## 6. Choices that the plan leaves open

1. **Training:** order, crop and flip are drawn on the processor, so they do not depend on the GPU. The linear layer of the VGG model starts with PyTorch's default values.
2. **Gradient guard:** each of the three numbers may pass by the first or by the second step.
3. **POEM:** the source entropies are the stored 32-bit values. The step is left out if no sample passes the filter, or if the loss is not finite. In the authors' public code the momentum still moves the weights when no sample is kept; ours does not. `samples_before_first_step` counts the batch of that first step too.
4. **`src`, `estimates`:** class counts are one per class only for the estimates of the pool.
5. **`attempts`** counts tries after features that are not finite. A repeat after an error of the GPU stands only in the log.
6. **Session label:** drawn by `begin`. All programs of one notebook session share it.
7. **Another code zip than that of session A** stops a session that has no finished work, and gives a warning to one that has. The analysis refuses jobs that were made with different code files.
8. **Extra files** that section F does not name: `run_settings.json`, `models/READY.json`, `models/<model>_source_files.json`, `reports/training_attempts_<model>.json`, `reports/hardware_and_libraries.json`. In the results zip, `MANIFEST.json` holds the list of jobs; there is no `completeness.json`.
9. **A frozen prediction check** (99.9%, check 6) stops the job at once and does not wait for the analysis.

10. **If the second source model fails twice,** `READY.json` names it under `failed_models`, and its jobs are left out everywhere. If the first model fails, session A stops.
11. **Errors that pass** (Drive, GPU): a job is started again after 30 and 180 seconds, and once more after all other jobs. A Drive that does not answer never stops the computing. Only the copy at the very end must succeed (60 attempts).
12. **`connected.txt`** in the Drive folder is written by `begin`. Without it or the code zip nothing is written: the folder could be an ordinary folder of the machine after a lost connection.
13. **A lock of a lost session** is waited for inside `begin`, up to 15 minutes. A newer sign of life stops the new session.
14. **Jobs of another session** can be named with their full name in `JOBS`.
15. **If the code zip must be replaced after session A has written `READY.json`** (an error in the code, before any cell is computed): stop all sessions, put the new zip on Drive, delete `models/READY.json`, run A again. It keeps the trained models and writes a new `READY.json` after a few minutes. Grid jobs that were started with the old zip cannot go on with the new one.

## 7. How to run a short test

Unit tests, processor only, a few minutes:

    python -B -m pytest -q test_methods.py test_run_code.py test_pub_scores.py

All four sessions at the same time on invented images with a very small network; no image file is needed:

    ../test_out/rehearse.sh EMPTY_FOLDER PYTHON

Real images, processor: `../test_out/real_check100.py` (CIFAR-100-C, both real networks, 100 classes) and `../test_out/real_check.py` (CIFAR-10-C with the old checkpoint, compared with the earlier records).

## 8. What was tested on 28 December 2026 (an Apple computer, processor only, PyTorch 2.5.1)

Nothing here was run on an NVIDIA GPU or on Google Drive. A folder on the disk took the place of Drive. The speed on Colab was not measured.

- **Unit tests:** all 104 pass (`../test_out/pytest.log`).
- **Four sessions at the same time**, invented images, very small networks (`../test_out/rehearsal.log`), repeated after R5p was added: B, C and D started first and waited for A. All programs of A were killed after its first block, and A went on. The machine of D was lost, another machine with the letter D was refused at first and went on after 15 (simulated) minutes. FINISH ran once in the middle and once at the end. All jobs of all 15 parts were complete, and the cells of the timing test were equal in every number in all sessions.
- **Real CIFAR-100-C, both real networks, 100 classes** (`../test_out/real_check100.log`): the 19 image files have the fixed SHA-256. Both networks were trained for 20 epochs on 500 images only. One condition of one block, POEM, AETTA from the stored weights, one long stream of 64 images, and FINISH worked for the ResNet-18; the same without the long stream for the VGG-16.
- **CIFAR-10-C with the old checkpoint** (`../test_out/real_check.log`): 6 of 6 cells of the earlier package were reproduced in every bit (accuracies, features, draws).
- **Real CIFAR-100-C, second check** (`../test_out/real_run100.py`, `real_run100.log`): training of the VGG-16 killed in the middle, started again as attempt 2, and not trained a third time; its weights are those of an uninterrupted training in every bit. Then a VGG-16 block with batch 200 (mild), 16 (aggressive, imbalanced) and 8 (mild, single class): killed in the middle, nothing left behind, computed again, one line in the list. POEM one pass, AETTA, clean streams and R5p (ResNet-18, 64 images only, so POEM made no step there). The analysis reads the zips.
- **Against the earlier Colab records**, CIFAR-10-C with the old checkpoint (`../test_out/compare_with_colab.py`, `.log`): 12 cells with all batch sizes, strengths and candidates. Same draws in all. The benefit is equal in 10 cells and differs by one image of 2,000 in two. The largest difference of a feature is 0.0013 (norm of the update).
- **Not tested on real images:** batch 200 with the aggressive strength (too slow here; it ran on invented images), a long stream of full length, R5x and R6.

**Speed on an Apple computer (processor only)**, 4 threads, other programs running: ResNet-18, seconds per cell without extra passes: 168 (batch 200, mild, EATA), 75 to 116 (batch 16, aggressive), 28 (batch 8, mild); extra passes over 15,000 images 110 to 150. VGG-16: 54 to 95, 35 to 42, 15 to 16; extra passes 39; POEM 15 to 21. The earlier Colab run needed 0.4 to 1.9 seconds for the same ResNet-18 cells, 50 to 180 times less.

**After the review** (same day, about 21:20 to 22:00): see `../REVIEW.md`, "What was tested". The tests above were made before the review.

**Expected hours on the G4 machine** (`../test_out/g4_hours.py`; from the times of the earlier Colab run, wrong by a third or more; without data, training and waiting for session A, about 1 to 2 hours more):

| Session | Hours until each part is finished |
|---|---|
| A | R1 3.2, R1p 3.9, R5p 5.2, R1a 10.1, R3 10.4 |
| B | R1 3.2, R5 4.3, R5p 5.2, R5x 6.2, R6 8.9 |
| C | R1 1.6, R2 3.2, R5x 5.6, R2p 6.0, R2a 8.9 |
| D | R2 3.2, R7 6.5, R3 6.7, R7p 6.9, R7a 8.9 |

**Expected size of the zips**, from the measured size of single arrays: results zip about 15 to 25 MB; predictions zip of the ResNet-18 about 1.0 GB, of the VGG-16 about 0.8 GB, if everything is run.
