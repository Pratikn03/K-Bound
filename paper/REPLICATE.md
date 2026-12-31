# Replicating the analyses of the revised paper

This guide lists, for each study, what can be computed again from the repository, which release file is needed, which
versions are required, and what needs a GPU and a data set. [`TABLE_MAP.md`](TABLE_MAP.md) names the result file behind
each table. The general software checks are in
[`docs/research/kbound/REPRODUCE.md`](../docs/research/kbound/REPRODUCE.md).

## 1. Preparation

Clone the repository with its full history. All commands start from the root of the repository.

The analysis scripts check the versions of Python, NumPy, SciPy and scikit-learn and stop if they differ. Three
environments cover all studies:

| Environment | Python | Packages | Used for |
|---|---|---|---|
| A | 3.11.14 | [`requirements-analysis-py311.txt`](requirements-analysis-py311.txt): NumPy 2.3.5, SciPy 1.17.1, scikit-learn 1.9.0 | most studies |
| B | 3.12.13 | [`requirements-imagenet-r-py312.txt`](requirements-imagenet-r-py312.txt): NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.0 | ImageNet-R |
| C | 3.12 | [`requirements-main-panel-py312.txt`](requirements-main-panel-py312.txt): NumPy 2.4.4, SciPy 1.17.1, scikit-learn 1.8.0 | main panel, Office-Home (S39, S40) |

Release files are attached to
[`kbound-revision-r1-data`](https://github.com/Pratikn03/K-Bound/releases/tag/kbound-revision-r1-data). Save them under
these names:

| Release file | Save as | SHA-256 |
|---|---|---|
| `kbound_replication_colab_bundle.zip` | `experiments/kbound/replication_cifar10c_sources/colab/colab_bundle.zip` | `c42d7f512a2470261c31320340e6af708166e6a181d31a921029ad85f29ddcd4` |
| `kbound_published_baselines_colab_bundle.zip` | `experiments/kbound/published_baselines_cifar10c/colab/colab_bundle_baselines.zip` | `1a6ac28050ba132b08290d31bc8d5acb109ce7ac472b15866cbde4f4cb63c760` |
| `kbound_15types_colab_bundle.zip` | `experiments/kbound/rerun_cifar10c_15types/colab/colab_bundle_15types.zip` | `8a93ece694414b841aa00b1726cb408122e4707e2c583dcf71898f1add1d0228` |
| `kbound_cifar100c_predictions_resnet18_s201.zip` (798 MB) | any folder, same name | `d35287f86983aa70489e7447078b1829ce525f2f4726240596fd61a379fb3838` |
| `kbound_cifar100c_predictions_vgg16bn_s202.zip` (658 MB) | any folder, same name | `17686d260f3bcabc4d4d5937f188377d0ffd8bf7ec0879da03942edd5a0c9241` |

## 2. Studies

The README of each study gives the commands. "Repository" means that no release file, GPU or data set is needed.

| Study (folder under `experiments/kbound/`) | Tables | From the repository | With a release file | Environment |
|---|---|---|---|---|
| [`cifar100c_second_benchmark/`](../experiments/kbound/cifar100c_second_benchmark/README.md) | S85 to S117, S119 | S116, S117; table layout of S119 | S85 to S115 and S119: both prediction archives | A |
| [`natural_imagenet_r/`](../experiments/kbound/natural_imagenet_r/README.md) | 11, S64 to S70 | complete analysis | none | B |
| [`replication_cifar10c_sources/`](../experiments/kbound/replication_cifar10c_sources/README.md) | S71 to S74 | none | complete analysis: replication bundle | A |
| [`published_baselines_cifar10c/`](../experiments/kbound/published_baselines_cifar10c/README.md) | S76 to S79 | none | complete analysis: baselines bundle | A |
| [`rerun_cifar10c_15types/`](../experiments/kbound/rerun_cifar10c_15types/README.md) | S54, S57, S58 | complete analysis | conversion of the raw records: 15-types bundle | A |
| [`main_panel_corrected_v1/`](../experiments/kbound/main_panel_corrected_v1/README.md) | 6 to 9, 12, 13 and the supplement tables named in the table map | records and results can be read and compared | conversion of the raw records: replication bundle | A and C |
| [`officehome_recomputed_v1/`](../experiments/kbound/officehome_recomputed_v1/README.md) | S39, S40, S52 | complete analysis | none | A and C |
| [`added_controls_v1/`](../experiments/kbound/added_controls_v1/README.md) | S60, S61 | complete analysis | none | A |
| [`timing_cost_v2/`](../experiments/kbound/timing_cost_v2/README.md) | S118 | table from the saved readings | none | any |
| [`figure_mixture_v2/`](../experiments/kbound/figure_mixture_v2/README.md) | main Figure 5 | complete | none | A |
| [`results/synthetic_diagnostic/`](../experiments/kbound/results/synthetic_diagnostic/README.md) | S2, S3 | complete | none | any |
| [`sar27_imagenetc_seed0_records/`](../experiments/kbound/sar27_imagenetc_seed0_records/README.md) | S6 | records can be read; no script writes the table | none | |

Some analyses write over the saved files or refuse to run while saved results are present. The READMEs say so and give
the command that moves them.

## 3. What was compared

The analyses above were run again on macOS/arm64 with the versions in the table. The numbers agree with the saved result
files, with these exceptions:

- the simulation behind Table S2 differs in 7 of 213 values by 0.001;
- time stamps and recorded hashes or paths of input files differ.

## 4. New experiments

Repeating a run needs a GPU and the data sets described in [`DATA.md`](../DATA.md):

| Run | GPU | Data |
|---|---|---|
| CIFAR-100-C | NVIDIA | CIFAR-100, CIFAR-100-C |
| Replication, published estimators, 15 corruption types | NVIDIA | CIFAR-10, CIFAR-10-C |
| ImageNet-R | about 8 GB of memory | ImageNet-R, torchvision ResNet-50 weights |
| Office-Home | Apple GPU for the script as run | Office-Home, source model (not in the repository) |
| Timing | any; times depend on the machine | CIFAR-10-C |

The weights of the CIFAR-10 source models are in
[`replication_cifar10c_sources/checkpoints/`](../experiments/kbound/replication_cifar10c_sources/checkpoints/README.md).
