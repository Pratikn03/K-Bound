# Comparison with published accuracy estimators on CIFAR-10-C

Six published label-free estimators (AC, DoC, ATC, COT, nuclear norm and AETTA) were computed on every cell of the main
grid and used as decision rules next to KGA. Supplement Tables S76 to S79 report the results.

| Path | Content |
|---|---|
| `PLAN.md`, `METHODS.md` | Plan fixed before the run, and definitions of the estimators |
| `colab/` | Code as run, notebooks and instructions |
| `colab_results/unpacked/` | Raw records and logs of the run (6,480 cells); `kbound_published_baselines_results.zip` holds the same files |
| `analysis/` | Analysis script and its tests |
| `results/` | Result file, summary and tables behind the paper |

## Checks without further files

`results/analysis.json` and `results/tables/` can be compared with the paper, and the raw records can be read.

## Running the analysis again

1. Install the versions in `paper/requirements-analysis-py311.txt` (Python 3.11.14).
2. Download `kbound_published_baselines_colab_bundle.zip` from the release
   [`kbound-revision-r1-data`](https://github.com/Pratikn03/K-Bound/releases/tag/kbound-revision-r1-data) and save it as
   `experiments/kbound/published_baselines_cifar10c/colab/colab_bundle_baselines.zip`. SHA-256:
   `1a6ac28050ba132b08290d31bc8d5acb109ce7ac472b15866cbde4f4cb63c760`.
3. The comparison with the replication run also reads
   `../replication_cifar10c_sources/colab_results/kbound_replication_results.zip`, which is in the repository.

From the repository root:

```bash
S=experiments/kbound/published_baselines_cifar10c
python3.11 $S/analysis/analyze_baselines.py --results $S/colab_results/kbound_published_baselines_results.zip --out /tmp/baselines
diff -r $S/results /tmp/baselines
```

No GPU is used. The run takes about 20 seconds and gives the saved files again.

## What needs a GPU and the data sets

The 6,480 cells need an NVIDIA GPU, CIFAR-10 and CIFAR-10-C. `colab/README_COLAB.md` describes the run. The tests in
`colab/` need torchvision.

## Notes on the wording

`PLAN.md` is kept as fixed before the run, because the analysis script checks its text. It contains working language.
Dated entries at its end were added before the results were read. `REVIEW.md` records internal checks of the code.
