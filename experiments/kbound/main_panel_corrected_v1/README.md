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
the working copies exist. `build/make_panel.py` reads the raw records of the runs, which are
not in this repository. The scripts are here so that the procedure can be read and repeated
with new runs.

Table 7 of the main text and several other tables were computed with scikit-learn 1.8.0 and
NumPy 2.4.4; `TREES.md` says which. With another version of scikit-learn a few decisions near the
boundary can differ.
