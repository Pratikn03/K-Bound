# Review of the 15-type Colab bundle: findings, decisions, changes

27 December 2026. The findings are those of the independent review (`REVIEW_FINDINGS.md`, which describes the zip `ca81bae7...05ef`). Each was checked again before anything was changed.
The zip was rebuilt: `colab/colab_bundle_15types.zip`, SHA-256 `8a93ece694414b841aa00b1726cb408122e4707e2c583dcf71898f1add1d0228`. Upload the zip and the notebook together; the old and the new ones do not mix.
Grid, settings, limits, generator and checkpoint are unchanged. Nothing here was run on Google Colab or an NVIDIA GPU.

**If a run was already started with the old zip:** finish it with the old zip and the old notebook. The new files refuse to continue an old results folder ("started with other files or settings").
The analysis scripts accept results of either version.

## Findings

| Finding | Decision | Change |
|---|---|---|
| **S1.** The analysis after the run does not exist; the plan does not name it | Confirmed. `s7` reads the old layout only | PLAN.md section 6: scripts, hashes, versions (scikit-learn 1.9.0). New folder `analysis/`: `convert_records.py` (reads `records/original/` only), `compare_old_new.py`, `run_analysis.py`, `scripts.json`, and `test_on_old_records.py` |
| **N1.** A cell recorded twice cannot be repaired, but the notebook says "Run all" | Confirmed. The message is repaired, not the record: an automatic choice between two records would be worse | `package_results.py` counts records that Run all cannot repair. The last cell then says "NOT COMPLETE ... do not choose it again". README item 34 |
| **N2.** `clean_here()` looks only for `test_batch` | Confirmed: with only `test_batch` present, torchvision refuses the folder | The notebook asks torchvision itself. A cut-off folder is unpacked or downloaded again |
| **N3.** A damaged zip gives a bare `BadZipFile` | Confirmed | Clear message in the Drive cell; README item 38 |
| **N4.** If Drive is unmounted, copies go to local folders and look successful | Confirmed from the code | `check_drive()` in `kb_common.py`, called before every copy to Drive and before packing. The long run goes on and the monitor shows the warning. Only the folder `/content/drive` is concerned |
| **N5.** The TF32 entry is a fixed text | Confirmed | `run_replication.py` reads both switches from PyTorch |
| **N6.** The first 24 cells cover `gaussian_noise` only | True, no change. All 15 image files are checked by SHA-256 before, and the comparison runs every two minutes from 300 cells on | none |
| **Passed:** arguments, frozen values, hashes, no private names | Checked again: five manifests equal except seed and folder; 4,050 reference values equal; all hashes of the new zip right; no private name or path | none |
| **Passed:** same computation, gradient check, resume, logs | Partly run again, see below. Not repeated: the generator's own loop, the planted gradient errors, the NOT_SAME limits. That code was not changed | none |
| **Deviation of the reviewer:** more than two processes for a short time | Noted. No effect on the bundle | none |

`build_bundle.py` now also writes the hashes of the analysis files into `FREEZE_COLAB_15types.json`.

## Tests after the changes (CPU only)

1. **Repairs.** N1: complete, missing and double records each give the right last line. N2: only `test_batch`, all files, one cut-off file, and the repair by the fallback cell. N3: a cut-off and an altered zip.
   N4 with a stand-in folder: copy and packing refuse, no folder is made, copying works when mounted. N5: the entry follows the switch. All passed.
2. **Whole notebook**, all 14 code cells, with a stand-in for `google.colab`, `TEST_ONLY`, no download, two workers, and a light copy (1 pass instead of 50, 64 evaluation images): finished with 12 of 12 records, including timing and self-test.
   A second machine restored everything from the Drive folder and made its own gradient check.
3. **Interruption.** Launcher and workers killed after 4 of 12 cells, working folder deleted, notebook started again: 12 records, none twice, identical to the uninterrupted run.
4. **Full size**, the real zip: gradient check passed (0.10%), clean accuracy 0.8737. Three cells (seed 0) have the frozen accuracy of the saved records and are identical to the cells computed before the changes.
5. **Analysis on the old records**, written in the new layout with false repeat cells under `short_test/` and `self_test/`: the converter gives back all 4,050 records in value and order. Eight kinds of bad input are refused.
   The comparison finds no difference, and finds planted ones. The whole chain was then run through `run_analysis.py`: `s7`, `s10` and `s12` give the stored results again
   (within 1e-9), except the finishing times of the runs and the scikit-learn 1.8.0 extra result of `s12`. A first attempt failed: two input folders of `s10` were missing in the copied tree; they were added.

## Open

- Everything that needs Colab: NVIDIA numerics and determinism, whether the limits fit there, run time, GPU memory, `WORKERS="auto"`, real Drive (also the new mount check), the downloads, the browser download.
- PLAN.md has no rule for a cell whose features are not finite after two tries. The converter stops on it.
- `make_tables.py`, which prints the tables, was not run with new results. The scikit-learn 1.8.0 extra result of `s12` is not made by `run_analysis.py`.
- The exact generator version of the original run was never committed.
