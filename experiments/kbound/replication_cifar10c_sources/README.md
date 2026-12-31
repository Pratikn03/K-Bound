# Replication of the main CIFAR-10-C panel on two further source models

The main panel (six corruption types, Tent, EATA and SAR, five stream seeds) was computed again on the original source
model and on two independently trained ResNet-18 models. Supplement Tables S71 to S74 report the results.

| Path | Content |
|---|---|
| `protocol/` | Protocol versions, amendments and the freeze file with the code hashes |
| `colab/` | Code as run, notebook and instructions (`README_COLAB.md`) |
| `colab_results/unpacked/` | Raw records and logs of the run (19,440 cells); `kbound_replication_results.zip` holds the same files |
| `analysis/` | Analysis script, its description (`README.md`), open choices (`CHOICES.md`) and tests |
| `results/` | Result file, verdicts and tables behind the paper |
| `checkpoints/` | Weights of the three source models; its README says where the scripts expect them |

## Checks without further files

`results/analysis.json` and `results/tables/` can be compared with the paper (see `paper/TABLE_MAP.md`), and the raw
records can be read from `colab_results/unpacked/records/`.

## Running the analysis again

1. Install the versions in `paper/requirements-analysis-py311.txt` (Python 3.11.14). The script refuses others.
2. Download `kbound_replication_colab_bundle.zip` from the release
   [`kbound-revision-r1-data`](https://github.com/Pratikn03/K-Bound/releases/tag/kbound-revision-r1-data) and save it as
   `experiments/kbound/replication_cifar10c_sources/colab/colab_bundle.zip`. SHA-256:
   `c42d7f512a2470261c31320340e6af708166e6a181d31a921029ad85f29ddcd4`. The script reads the reference hashes from it.
3. The script does not write over an existing analysis, so move the saved results first. From the repository root:

```bash
S=experiments/kbound/replication_cifar10c_sources
mv $S/results $S/results_published
python3.11 $S/analysis/analyze_replication.py --results $S/colab_results/unpacked
diff -r $S/results $S/results_published
```

No GPU is used. The run takes 20 to 30 minutes with two worker processes. It gives the
saved files again.

## What needs a GPU and the data sets

The 19,440 cells need an NVIDIA GPU, CIFAR-10 and CIFAR-10-C (see `DATA.md`). `colab/README_COLAB.md` describes the run.

## Notes on the wording

The protocols, `colab/README_COLAB.md` and the code are fixed by hashes and are kept as written. They contain working
language of the time of the run. The files `REVIEW.md` and `REVIEW_FINDINGS.md` record internal checks of the code.
`protocol/RUN_NOTES_v1.md` is an earlier plan for another computer that was not carried out.
