# Second benchmark: CIFAR-100-C with two source models

KGA, simpler rules and published methods on CIFAR-100-C with a ResNet-18 and a VGG-16 source model. Supplement Tables S85
to S117 and S119 report the results.

| Path | Content |
|---|---|
| `PLAN.md`, `METHODS.md` | Plan fixed before the run with dated later entries, and definitions of the methods |
| `colab/` | Code as run, notebooks and instructions |
| `colab_results/unpacked/` | Raw records, reports and logs of the run |
| `analysis/` | Analysis program and its description |
| `results_reading_2/` | Results behind the paper, both source models |
| `results_reading_1/` | Earlier reading with ResNet-18 only; not used in the paper |
| `extra_after_plan/` | Cost tables, the check on separate test images and an exploratory check, added after the plan |
| `test_out/` | Logs of the tests made before the run |

## Files in the release

Two archives with the predicted class of every image in every cell, and the trained models, are attached to the release
[`kbound-revision-r1-data`](https://github.com/Pratikn03/K-Bound/releases/tag/kbound-revision-r1-data). They may be
saved in any folder.

| File | Size | SHA-256 that the analysis requires |
|---|---|---|
| `kbound_cifar100c_predictions_resnet18_s201.zip` | 798 MB | `d35287f86983aa70489e7447078b1829ce525f2f4726240596fd61a379fb3838` |
| `kbound_cifar100c_predictions_vgg16bn_s202.zip` | 658 MB | `17686d260f3bcabc4d4d5937f188377d0ffd8bf7ec0879da03942edd5a0c9241` |

## Running the analyses again

Install the versions in `paper/requirements-analysis-py311.txt` (Python 3.11.14). The programs read the results as one
archive. Make it from the unpacked records, from the repository root:

```bash
S=experiments/kbound/cifar100c_second_benchmark
(cd $S/colab_results/unpacked && zip -qrD ../kbound_cifar100c_results.zip .)
Z=$S/colab_results/kbound_cifar100c_results.zip
```

Without the release files:

```bash
python3.11 $S/extra_after_plan/cost_table.py $Z /tmp/c100_cost                                            # S116
python3.11 $S/extra_after_plan/cost_outcome_table.py $Z $S/results_reading_2/analysis.json /tmp/c100_cost  # S117
python3.11 -I $S/extra_after_plan/separate_images_table.py $S/extra_after_plan/out/separate_images.json /tmp/tab_separate_images_c100.tex  # S119
```

With both release files in the folder `P`:

```bash
python3.11 $S/analysis/analyze_cifar100c.py --results $Z --out /tmp/c100 --workers 4 --cache /tmp/c100_cache \
  --predictions $P/kbound_cifar100c_predictions_resnet18_s201.zip $P/kbound_cifar100c_predictions_vgg16bn_s202.zip
```

This makes the files of `results_reading_2/` (Tables S85 to S115). No GPU is used. It takes about 50 minutes with four
worker processes. All numbers agree with the saved files; `analysis.json` differs only in the recorded hash of the archive
`kbound_cifar100c_results.zip`. `analysis/README.md` describes the options. The result behind Table S119 comes from the same
archives, in about 45 minutes:

```bash
python3.11 $S/extra_after_plan/separate_images.py $Z --out /tmp/separate_images --workers 3 \
  --predictions $P/kbound_cifar100c_predictions_resnet18_s201.zip $P/kbound_cifar100c_predictions_vgg16bn_s202.zip
```

All 5,802 values agree with `extra_after_plan/out/separate_images.json`; the field `whole_pool_equals_registered_analysis` is
empty unless the option `--registered` names the saved `analysis.json`.

## What needs a GPU and the data sets

The run needs an NVIDIA GPU, CIFAR-100 and CIFAR-100-C (see `DATA.md`). `colab/README_COLAB.md` describes it.

## Notes on the wording

`PLAN.md` and `METHODS.md` are kept as written, because the analysis checks their hashes. They contain working language,
for example references to comments that led to a part of the plan and to a coordinator of the work. `SCOUT.md` holds
technical notes from before the plan, and `REVIEW.md` records internal checks of the code.
