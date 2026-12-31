# CIFAR-10-C grid with 15 corruption types

The grid of 15 corruption types (1,350 cells for each of Tent, EATA and SAR) was computed again on one platform. It is
used for the designs in which a corruption type is not seen in calibration (Tables 6 and 13; S54, S57, S58, S60 and
S61).

| Path | Content |
|---|---|
| `PLAN.md` | Plan fixed before the run |
| `colab/` | Code as run, notebook and instructions |
| `colab_results/unpacked/` | Raw records and logs of the run; `kbound_15types_results.zip` holds the same files |
| `colab_results/new_panel/` | The records in the layout that the analysis scripts read |
| `colab_results/analysis/` | Results of the three analyses |
| `colab_results/compare_old_new.json` | Comparison with the earlier records |
| `analysis/` | Scripts |

## Running the analysis again

Install the versions in `paper/requirements-analysis-py311.txt` (Python 3.11.14). From the repository root, without
further files:

```bash
S=experiments/kbound/rerun_cifar10c_15types
python3.11 $S/analysis/compare_old_new.py --new $S/colab_results/new_panel --out /tmp/compare_old_new.json
python3.11 $S/analysis/run_analysis.py --panel $S/colab_results/new_panel --tree /tmp/tree15 --out /tmp/analysis15 --workers 3
```

The first command takes seconds, the second about four to eight minutes. The second prints lines that begin with "claims that do not agree".
They compare the new grid with statements of the earlier version of the paper and are not errors. All results agree
with the saved files, except a recorded list of folder names in `s7_unseen_type_designs.json`.

The conversion of the raw records into `new_panel/` also needs the release file `kbound_15types_colab_bundle.zip` from
[`kbound-revision-r1-data`](https://github.com/Pratikn03/K-Bound/releases/tag/kbound-revision-r1-data), saved as
`experiments/kbound/rerun_cifar10c_15types/colab/colab_bundle_15types.zip` (SHA-256
`8a93ece694414b841aa00b1726cb408122e4707e2c583dcf71898f1add1d0228`):

```bash
python3.11 $S/analysis/convert_records.py --results $S/colab_results/kbound_15types_results.zip --out /tmp/panel15
diff -r $S/colab_results/new_panel /tmp/panel15
```

## What needs a GPU and the data sets

The 4,050 cells need an NVIDIA GPU, CIFAR-10 and CIFAR-10-C. `colab/README_COLAB.md` describes the run. That file and
the code are fixed by hashes and are kept as written. `REVIEW.md` and `REVIEW_FINDINGS.md` record internal checks.
