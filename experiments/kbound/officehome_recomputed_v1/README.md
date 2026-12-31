# Office-Home, recomputed for the revised paper

The Office-Home panel of the paper was run again for the revision with the code of the saved run
(`JUNE_CODE_SHA256.txt` lists the checksums of that code). This folder holds the records of that run and
the analysis that compares it with the saved records.

| Path | Content |
|---|---|
| `results/` | The result files of the four runs (validation and test domains; full panel and replication). |
| `analysis/` | The scripts that refit the gate on the new records, the comparison of old and new numbers (`OLD_VS_NEW.json`, `CELLS_OLD_VS_NEW.json`), the parity checks and the tables. |
| `run_correct.py`, `guard_officehome.py`, `run_all.sh` | The run scripts. |

The Office-Home numbers of the revised paper come from these files. The Office-Home result files elsewhere
in this repository (for example in `experiments/kbound/revision_r1/results/`) are the saved records of the
first submission and hold the earlier values.

Absolute paths of the machine on which the runs were made were replaced by `<repository>`, `<data>` and
`<home>` in these copies. No number was changed. The Office-Home images are not in this repository.
