# Independent review of the Colab bundle

27 December 2026. **Verdict: GO AFTER FIXES.** The computation is right. Two things must be fixed before the first Colab cell
(M1, M2). Nothing here was run on an NVIDIA GPU, real Google Drive or real Zenodo; no reviewer or builder could test that.

## Must fix

**M1. A new machine is not checked; an old result is shown as "PASSED".** The gradient report is copied to Drive and restored, and
`run_guard` returns it if GPU name and PyTorch version are the same. After deleting the working folder (a new Colab machine), the check
cell printed "PASSED" for all three checkpoints without computing a gradient. The study requires the proof on the machine that computes the cells.
In `kb_common.py`, `restore`, as first lines inside the loop:

    if os.path.basename(rel).startswith("gradient_guard_"):
        continue                      # every new machine must pass the gradient check itself

**M2. The protocol forbids this run as it stands.** Before the first Colab cell write version 2, or a dated entry in `protocol/AMENDMENTS.md`,
stating that no grid outcome of M101 or M102 has been seen, and:
- 2.4: Colab, NVIDIA GPU, versions recorded per cell; what happens if GPU or PyTorch version changes between sessions;
- 2.1/3.4: M0 is rerun on the full grid (19,440 cells); M0c is this rerun;
- 3.3: G1 limit 2% for all parameters (was 1%); G2 replaced by "NOT_CLOSE if more than 10% of the reference cells differ by more than 2 points"
  (was 48 of 50 equal, none off by more than 0.5); G3c limit 0.5 points (was 0.1);
- 2.7/2.11/7.2: record layout, checkpoint names, and job order (S2);
- 3.5: the 72 repeat cells are dropped, or how they will be run;
- 0.3: hashes of `colab_bundle.zip` and of the analysis script. The analysis script does not exist yet; write and freeze it before any record of M101 or M102 is opened.

Put the new text into the bundle (`PROTOCOL` in `build_bundle.py`).

## Should fix

**S1. The NOT_CLOSE stop comes very late.** It is tested only when a job of the original checkpoint ends. With 9 workers and planted errors of 30 points in every cell,
the run stopped after 8,353 of 19,440 cells. In `launch_all.py`, `run_jobs`, directly after `if time.time() - last_sync > SYNC_SECONDS:` add

    if disagrees(out) and not a.go_on_if_not_close:
        stop = "NOT_CLOSE"

Tried on a scratch copy (faster sync, simulated cells): stopped after 2,185 cells.

**S2. If the compute units run out, nothing can be analysed.** All five jobs of the original come first, seed102 last. Protocol 2.11 can use only
stream seeds complete for both new checkpoints. In `kb_common.py`, `make_plan`: `[[c, s] for s in seeds for c in ckpts]`. Correct the comment above `CHECKPOINTS`.
Tried on a scratch copy: runs to COMPLETE. Do this before the first start; afterwards the plan may not change.

**S3. A failing copy to Drive is invisible.** With an unwritable Drive folder the monitor showed a normal run; only `launcher.log` knew. A disconnect would then
lose everything since the last copy. In `run_jobs` keep `drive_error` (text of the `OSError`, empty after success) and `last_copy` (time of the last success), pass both
to `set_status`, and in `monitor`, before the loop over `failed`, print:

    if alive and st.get("drive_error"):
        say(f"\nWARNING: nothing has been copied to Drive for {(time.time() - st['last_copy']) / 60:.0f} minutes "
            f"({st['drive_error']}). Check that Drive is connected and not full; until then a disconnect loses the new cells.")

**S4. The short test is not repeated on another GPU.** Its records come back from Drive, so the cell prints "already done" and "this machine gives practically the same
results" about the earlier machine. In the notebook's short-test cell, after `SHORT = ...`, add `shutil.rmtree(SHORT, ignore_errors=True)`.

**S5. README.** Add after step 18: "If the units may not last for the whole run, that is no loss: the run goes stream seed by stream seed, and you can go on next month
or on another GPU." (true after S2). Add under "If something goes wrong": "'WARNING: nothing has been copied to Drive': free space on Drive or run the second cell again."
Step 14 says "copy that message"; add "and the lines above it".

After the changes run `build_bundle.py` again (hashes change), upload the new zip **and** the new notebook, and repeat the rehearsal.

## Notes

- N1. The 24-cell test covers batch 200 only. `--one-per-setting` instead of `--max-cells 24` would cover all six settings with 18 cells.
- N2. The expected time assumes that all workers are always busy. With 15 jobs and, say, 9 workers the last round has 6, so the real time can be longer.
- N3. After NOT_CLOSE the launcher says "Bring back the zip file", but the notebook's last line says "Choose Run all to try again". For the state "stopped" show only the first.
- N4. The README does not mention the rehearsal switch `TEST_ONLY`; the first cell explains it. No need for the real run.

## Evidence

1. **Runner against generator.** The generator's own `run_cifar_benchmark` was run for stream seed 3 with stubbed adapters and real images: same order of 432 conditions; the
   image tensors and labels it built equal the runner's by hash in every condition compared (226 of 432, including the first 20; the others were skipped as on a resume);
   all 432 stored draw hashes match. Steps, learning rates, class count and SAR arguments passed by the generator are those in the runner. Accuracy calls (source model in evaluation
   mode, adapted model in training mode, chunks of 512) and the feature call are the same.
   Six full-size cells of the original checkpoint on the CPU, not used by the builder (seed 4 fog|s5|tiny|single_class|mild|r1; seed 2 contrast|s5|small|imbalanced|mild|r0; three adapters):
   benefit equal in 6 of 6, largest feature difference 3.5e-5. Batch 200 and the aggressive setting were not run here.
2. **Resume.** Killed after 1 and after 4 of 6 cells, plus a cut-off line: records and order equal the uninterrupted run, 6 records, none twice.
3. **Gradient guard.** Uses the same loader, `_clone_for_tta`, entropy loss and `requires_grad_(True)` input as the cells, on the same device settings; it compares with a 64-bit CPU gradient
   and checks the first BatchNorm layer separately. On the CPU this shows only that the code works (0.10%). See M1.
4. **Check against saved.** 200 sampled cells: no difference; also none in all 6,480. The 864 Tent and EATA cells of seed 0 are excluded. 9.95% of cells off by 2.1 points: CLOSE; 10.1%: NOT_CLOSE; 50% off by 1.9: CLOSE.
5. **Notebook.** Every path derives from the first cell. The address is Zenodo record 2535967, which I know to be CIFAR-10-C, but it was not opened (no network). The download cell was run against a local
   server: full download, continuation of a half file, complete file left by an interruption, and server down (clear message) all behave. The Drive fallback works. All 8 data hashes equal the local files and the protocol. Nothing is analysed
   beyond the comparison of the original checkpoint.
6. **README.** Can be followed without help; additions in S5.
7. **Zip.** Integrity passed; 46 checksums right; every repository file and script byte-identical to its source; checkpoints and generator match the protocol. No path, user name or machine name.
8. **Launcher.** One, two and three workers: identical records in identical order. A worker killed with signal 9 was reported and restarted; then the launcher was killed, its workers stopped, the monitor said "not going on", and a relaunch
   gave the one-worker records exactly. A second process on the same job is refused by the lock. 20,000 random machines: the number of workers never exceeded 75% of free memory or cores minus one (minimum one).
9. **Completeness and packing.** Planted missing record, duplicate, both together, non-finite benefit and wrong stream: each reported. Full grid: 15 record files in the zip, three SHA-256 values recomputed and right.
10. **Whole notebook.** From a fresh unpack in rehearsal mode on the CPU: all 14 code cells passed, COMPLETE, zip named. Second session with an empty working folder and cut-off records on Drive: completed without a duplicate.
11. **Time.** Not measurable here. Rough guess from the Mac's speed and usual GPU ratios, uncertain by a factor of two: A100 15-35 h, L4 45-80 h, T4 100-170 h. The timing cell decides. The run over several sessions
    is handled, but a Colab Pro allowance may not cover it, hence S2.

Items 2, 8 (records) and 10 used a light copy because the Mac was overloaded by other studies: 100 evaluation images instead of 2,000, 2 adaptation steps instead of 10, smaller guard and clean check, with draw hashes,
checksums and test reference regenerated; the notebook ran with 2 workers. Items 8 (kill at scale), S1 and S3 also used a stand-in for the runner that replays saved values. Several tests took longer than five minutes.
