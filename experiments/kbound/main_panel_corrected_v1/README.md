# The recomputed main CIFAR-10-C panel and the results built on it

For the revised paper the main CIFAR-10-C panel (six corruption types) and the 15-type grid were
computed again, and every analysis that reads them was run again. This folder holds the recomputed
records, the results of those analyses, and a comparison of every affected number with its earlier value.

## What is here

| Path | Content |
|---|---|
| `panel/` | The recomputed records of the main panel (per-condition results for Tent, EATA and SAR, five stream seeds). |
| `results_new/GROUP/...` | The result files that each analysis group wrote from the recomputed panels. `GROUP` is `core`, `rules`, `transfer`, `unseen_types`, `r1_tables` or `controls`. Below `GROUP/`, a file keeps the path it has in this repository. |
| `results_new/GROUP/paper_tables/` | The tables and figure data that the group wrote for the paper from these results. |
| `results_new/MANIFEST.json` | Size and SHA-256 of every file in `results_new/`. Three receipts that record a path of the machine they were written on are listed there and not published. |
| `OLD_VS_NEW.json`, `OLD_VS_NEW.md` | Every number of the paper that depends on these panels, with its earlier and its recomputed value and the result file it comes from. |
| `INVENTORY.json`, `INVENTORY.md` | The list of places in the paper that depend on these panels. |
| `build/` | The scripts that made the panel, ran the groups and collected the results. |
| `TREES.md`, `PANEL_CHECK.md` | How the work was organised and how the panel was checked. |

## Which files hold the numbers of the revised paper

Result files of the same path exist elsewhere in this repository, for example under
`experiments/kbound/revision_r1/results/` or `experiments/kbound/revision_r5_paper_support/results/`.
Those are the saved records of the first submission. Where a number of the revised paper depends on
the main panel or on the 15-type grid, the file under `results_new/GROUP/` is the one behind it.
`paper/TABLE_MAP.md` names the file for each table.

The 15-type grid itself is in `experiments/kbound/rerun_cifar10c_15types/`.

## What cannot be rerun from this repository alone

Each group ran in its own working copy of the repository (several gigabytes together), and those copies
are not published. `build/collect_outputs.py` copied the results from them; it can be rerun only where
the working copies exist.

`build/make_panel.py` makes `panel/` from the raw records. It reads
`../replication_cifar10c_sources/colab_results/kbound_replication_results.zip`, which is in this repository, and
`../replication_cifar10c_sources/colab/colab_bundle.zip`, which is the release file
`kbound_replication_colab_bundle.zip` (see the README of that study). It also needs the full Git history, because it
reads the gate code of the original run from commit 6a237ed4. It does not write over an existing `panel/`. After `panel/` is moved,

```bash
python3.11 experiments/kbound/main_panel_corrected_v1/build/make_panel.py --workers 3
```

makes the same files again in about six minutes (versions in `paper/requirements-analysis-py311.txt`).

## Software versions

Main Tables 7 to 9 and 12 and supplement Tables S8, S9, S15, S16, S25 to S30, S36, S37, S41, S56 and S62 were
computed with scikit-learn 1.8.0 and NumPy 2.4.4 (`paper/requirements-main-panel-py312.txt`). The other tables built on
these panels use scikit-learn 1.9.0 and NumPy 2.3.5 (`paper/requirements-analysis-py311.txt`). With another version of
scikit-learn a few decisions near a threshold can differ.
