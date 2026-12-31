# Inventory: every place of the paper that rests on the two CIFAR-10-C panels

Made on 28 December 2026 by `build/make_inventory.py`; machine-readable copy in `INVENTORY.json`. Nothing in `mainsrc/` or `supp/` was changed.

**Panels.** "Main panel" is the grid with 6 corruption types (2,160 cells per adapter); input `results/reconciled_panels_v1/source/cifar10c/`. "15-type grid" has 1,350 cells per adapter; input `results/win_hunt_v5/cifar10c_aggr/`. Both paths are relative to `experiments/kbound/` of `tree_new/` or `tree_old/`.

**A row** is one sentence, one table row, one plotted curve, or one generated table file. It is located by a quotation that was checked by script: it occurs on that line of the file (first 150 characters here, up to 260 in the JSON file). Struck-out text (`\del`) is not listed; it must not be changed. Line numbers are those of the sources before this pass.

**Kinds** (JSON field `kind`). `number`: the sentence holds a number; it can be a result or a constant of the design, and the owner of the row decides. `statement`: no number, but the wording rests on a result and must still be true. `table row or plot line`, `generated table or figure`: replace. `added from the map`: located by the quotation of the map.

**Mixed** = "yes": the sentence or table also counts ImageNet-C or another panel that is being removed. Only the CIFAR-10-C part belongs to this inventory; the structural edit removes the other part first (for example "on all six panels" becomes a statement on three).

**Differences from the two maps.** The maps were made for a replacement of stream seed 0 of Tent and EATA only. Here all 15 record files change, so
- the SAR rows and SAR numbers of the main panel, which the maps call clean, are listed too (their records change little: see `PANEL_CHECK.md`);
- the statements of section 1b of `MAP_main.md` ("stay true with the June records") are listed again, because they must be checked against the new records;
- the June values in the maps, and the wording changes that they propose, must NOT be used. Example: the maps say that the Holm value of Tent against always-adapt rises to 0.141. With the new records and scikit-learn 1.9.0 it is 0.09375 for both Tent contrasts (`replication_cifar10c_sources/results/analysis.json`), as printed now.
Every map row of class A, every row on the 15-type grid and every mixed row falls into a row here (`map_ids`). All quotations of both maps were found on their lines.

**Where the script is named "group chain"**, the row follows from several outputs of the group; the commands are in `build/run_group.sh`.

**Not listed:** places that rest only on ImageNet-C, RxRx1, Camelyon17, PACS, So2Sat, FMoW, PovertyMap, DomainNet, Office-Home, CCT-20, CIFAR-10.1, ImageNet-R or the three-checkpoint panel; simulations and theorems; design descriptions (cells, folds, seeds), which do not change.

**Text that becomes false because the platform changes** (not a number, easy to miss): `sec7_protocols.tex:7` (SAR records from "a five-seed rerun under one pinned software stack"); `suppR.tex:4` ("the primary panel was produced on macOS/arm64"); `suppN.tex:38` ("That panel differs from the current one only in its SAR records", "All five SAR seeds were therefore rerun"); `suppN2.tex:58, 65, 117, 121` and `sec8_results.tex:186` (the SAR configuration as the reason for the harm on the 15-type grid); `sec8_results.tex:26, 55` ("preserved historical Tent seed-0 run" for Figure 5); `suppL_S.tex:127, 131` (record hashes of the release audit).
