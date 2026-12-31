# Independent review of the Colab bundle for the 15-type grid

27 December 2026. **Verdict: GO.** Nothing found has to be fixed before the first Colab cell. S1 must be done before the new benefits are opened.
Reviewed zip: SHA-256 `ca81bae7...05ef`. The bundle was not changed. Nothing here was run on Colab, an NVIDIA GPU, real Drive or real downloads.

## Must fix before the run

None found.

## Should fix (can be done while the run is going on)

**S1. The analysis after the run is not written, and the plan does not name it.** PLAN.md section 5 says "the same analysis scripts" without naming them. According to
`revision_r5_paper_support/TABLE_MAP.md` they are `s7_unseen_type_designs.py` (S62), `s10_few_cluster_intervals.py` (S65) and `s12_interval_value_by_type.py` (S66), then `make_tables.py`.
`s7` reads `per_condition_cifar10c_{adapter}_seed{s}.json` and `result_manifest.json` from the old folder; the new run writes `records/original/seed{s}/cells.jsonl`. It cannot read the new results as it stands.
Fix: before the results zip is opened, add a dated entry to PLAN.md that names the scripts, their hashes and the scikit-learn version (1.9.0 in TABLE_MAP), and write the converter and the comparison script
(test them on the old records). The converter must read `records/` only: the zip also holds repeat cells under `short_test/` and `self_test/`. An entry in the repository copy of PLAN.md does not require a new zip.

## Notes (small, no action needed for the run)

- N1. A cell recorded twice has no repair: the job stays INCOMPLETE and the notebook keeps saying "Choose Run all to go on", which cannot help. I produced one only by deleting the working folder while an
  orphaned worker was still writing to it (see 5). Following the README does not lead there. The duplicate is reported, not hidden.
- N2. `clean_here()` looks only for `test_batch`, but torchvision checks all CIFAR-10 files. If the unpacking is cut off after `test_batch`, "All image files are here" is printed and the gradient cell then stops with
  "Dataset not found or corrupted". Way out: Disconnect and delete runtime, Run all.
- N3. A damaged zip stops the notebook, but with a bare `BadZipFile` message. The remedy is to upload the zip again.
- N4. If Drive were cleanly unmounted (not just failing), `mirror` would create ordinary local folders under `/content/drive` and report success. From the code; same in the sister bundle; not seen in practice.
- N5. `float32_shortcuts_tf32: false` in the job manifest is a fixed text, not read from PyTorch. The setting itself is right (see 3).
- N6. The 24 first cells cover `gaussian_noise` only, all three kinds of stream. Other types are first compared by the two-minute check from 300 cells on.

## Evidence

1. **Arguments.** Read from the five manifests: identical except seed and output folder: `--methods tent eata sar --batch-regimes small --aggressiveness aggressive --adapt-lr 0.004`, `sar_lr` null, layer 4 not frozen, not quick,
   no cell limit, PyTorch 2.5.1, 270 conditions per adapter. The bundle uses the same.
2. **Runner against generator.** I ran the generator's own `run_cifar_benchmark` for stream seed 3 with stubbed adapters. All 270 conditions: same order, same draw hashes, image tensors equal to the images those numbers
   stand for, 4 batches of 16, 2,000 evaluation images. Arguments passed to the adapters: 50 steps, lr 0.004, 10 classes, `sar_lr=None`, `freeze_layer4=False`, as in the runner.
   Six full-size cells through the runner (seed 2: `fog|s5|imbalanced|r1`, `snow|s3|single_class|r0`; three adapters) equal a direct call of the generator without the "requires gradient" mark: benefit and all 11 features
   identical in 6 of 6. Only equality was printed; I did not look at any benefit.
   **Frozen model against the saved records:** 90 conditions of seed 3 (every third) plus these two: accuracy equal in all, largest feature difference 2.1e-7. All 4,050 reference values in the bundle equal the saved records.
3. **Gradient check and settings.** Real: 64-bit CPU reference, same loader, clone and loss as the cells, first layer tested separately. Correct gradient passes (0.10%). Planted errors all fail: first layer zero, three times too large,
   bias 10% off, NaN. After a failure it stops again on a second try. TF32 is off for both switches, deterministic on, benchmark off, set before the model is loaded.
4. **Stops of the notebook** (its cells run here with a stand-in for `google.colab`): no zip: stops in the Drive cell with a clear message; no NVIDIA GPU: stops in the hardware cell; damaged zip: stops (N3).
   `check_data.py` with one changed byte in one file and one missing file: names both, exit code 1. With the right files: all 62 pass.
5. **Resume** (light copy: 1 pass instead of 50, full evaluation; 2 workers, 12 cells). Launcher killed with signal 9 and started again at once while both workers still lived; later everything stopped, working folder deleted, a cut-off
   line added on Drive, restored as a new machine: 12 of 12 records, none twice, equal in values and order to an uninterrupted one-worker run. The new machine made its own gradient report.
   In a first attempt I deleted the folder while an old worker was still writing: 7 records instead of 6 for one job, reported as INCOMPLETE. That was my test, not a Colab situation: a new Colab machine has no old worker.
6. **NOT_SAME stop**, planted: 1 of 24 cells off stops the first check; 3 of 300 pass, 4 of 300 stop the long run; a feature off by 0.0011 counts, by 0.0009 not; two images off do not count.
7. **Logs.** Runner, launcher, monitor and check logs of these runs show counts, times and frozen-model differences only. From the code, the one figure about a benefit is the difference between two identical self-test runs, if they differ.
8. **Zip.** All 45 bundle checksums and all hashes of the freeze file are right; every script, repository file, PLAN.md and the notebook are byte-identical to their sources; generator and checkpoint have the hashes in PROTOCOL_v2.md.
   No home path, user name or volume name in any text file. All modules load from the bundle, none from the repository.
9. **Problems of the sister review:** M1 (new machine not checked), S1 (late stop), S3 (silent Drive failure), S4 (short test not repeated) and S5 (README) are fixed here. M1, S1 tested (5, 6); S3, S4, S5 read only. S2 does not apply (one checkpoint).
10. **PLAN.md.** The commit in the manifests indeed lacks `--adapt-lr`; the first commit with it is `4bd5c197` (11 July). I compared that version with today's: streams, adapters, evaluation and features do the same here.

## Not checked

- Anything on Colab: NVIDIA GPU, CUDA numerics and determinism, whether the limits (2 images, 0.001, 1%) fit there, run time, `WORKERS="auto"`, GPU memory, Drive, browser download.
- The Zenodo and CIFAR-10 downloads, and whether Zenodo's files have the stored hashes.
- The timing cell, the self-test cell, the Drive warning and a full rehearsal of the notebook: read, not run by me.
- The version of the generator that made the original run was never committed; it can only be judged by the first committed one.
