# Office-Home, recomputed for the revised paper

The Office-Home panel of the paper was run again for the revision with the code of the saved run of June 2026. This
folder holds the records of that run and the analysis that compares it with the saved records. Supplement Tables S39, S40
and S52 rest on it.

| Path | Content |
|---|---|
| `results/` | The result files of the four runs (validation and test domains; full panel and replication) |
| `run_all.sh`, `run_correct.py`, `guard_officehome.py` | The run, with the check of the gradients that precedes it |
| `JUNE_CODE_SHA256.txt` | Checksums of the 14 files of the saved run |
| `analysis/` | The analysis: tables, the comparison of old and new numbers (`OLD_VS_NEW.md`) and the scripts |

The file names in `JUNE_CODE_SHA256.txt` were shortened to `<repository>` when machine paths were removed, so the lines
give checksums only. Four of them belong to files of this repository: `materialize_officehome.py`, `oh_candidates.py` and
`oh_data.py` in `experiments/kbound/officehome/`, and `val_multicandidate_residual.py` in
`experiments/kbound/theory_validation/`. The other files were changed after June 2026.

## Running the analysis again

Two environments are needed, because the tables of the paper use two versions of scikit-learn:

- `python3.11`: Python 3.11.14 with the versions in `paper/requirements-analysis-py311.txt` (Table S52);
- `$PY18`: Python 3.12 with the versions in `paper/requirements-main-panel-py312.txt` (Tables S39 and S40).

The shell scripts need zsh. From the repository root:

```bash
cd experiments/kbound/officehome_recomputed_v1/analysis
python3.11 prepare.py
zsh run_all.sh
python3.11 parity.py
$PY18 -B refit_sk18.py
zsh run_s6_sk18.sh
python3.11 replication_cells.py
python3.11 make_holds.py
python3.11 compare.py
python3.11 make_new_tables.py
python3.11 write_report.py
```

No GPU is used. The steps take about one hour. They write working copies to `trees/`, `trees18/` and `logs/`, which Git ignores, and
write over the files of this folder. The tables are in `tables/new/`; they and all values agree with the saved files.
Only recorded hashes of input files change, and the field `quotation_found` is empty without the LaTeX sources. With scikit-learn 1.9.0 instead of 1.8.0, nine rows
of `tab_e10a.tex` and the row of `tab_e10b_officehome_only.tex` differ; `OLD_VS_NEW.md` lists both.

`compare.py --sources` and `make_new_tables.py --printed` compare with the LaTeX sources of the submitted paper, which are
not in the repository. Both options may be left out.

## What needs a GPU and the data set

`run_all.sh` in this folder needs the Office-Home images (see `DATA.md`), the source model
`experiments/kbound/results/officehome_f0/f0_resnet50_rw_seed0.pt` and an Apple GPU. The source model is not in the
repository; `experiments/kbound/officehome/train_f0_officehome.py` trains one.
