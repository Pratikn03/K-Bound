# Weights of the three CIFAR-10 source models

ResNet-18 models for CIFAR-10, trained for this project. They are the source models of the main
CIFAR-10-C panel (`resnet18_cifar.pt`, called M0 in the protocol) and of the replication on two further
source models (`resnet18_seed101.pt` and `resnet18_seed102.pt`, called M101 and M102).

| File | Model | SHA-256 |
|---|---|---|
| `resnet18_cifar.pt` | M0, the original source model | `43333456a795bbe679966c14812f9964d8b3bf060d30ca2b3d5051cb8c9d7491` |
| `resnet18_seed101.pt` | M101 | `71eca7b9f9a85687da98f39e46ed82af4ea741b70f25fcc865d50823f1d3d12b` |
| `resnet18_seed102.pt` | M102 | `6270962977da0097ed7fa73b6062ec86c2ef3b5680011d3b665902bf24a942b3` |

The protocol in `../protocol/` gives the checksums, the clean accuracy and the training recipe of each
model. For M0 no training log was found; its recipe is inferred there. The same file `resnet18_cifar.pt`
is the model used by the runs in `published_baselines_cifar10c/` and `rerun_cifar10c_15types/`.

## How the scripts find the weights

No script reads this folder directly. The paths below are written in the scripts. Copy the files there from the root of
the repository.

| Script | Path that it reads |
|---|---|
| `../colab/run_replication.py` and the other scripts in `../colab/`, run in place | `../colab/checkpoints/` |
| `../colab/build_bundle.py` | `experiments/kbound/cifar/resnet18_cifar.pt` for M0; `experiments/kbound/results/task1_independent_models_replication/` for M101 and M102 |
| `build_bundle_baselines.py` in `published_baselines_cifar10c/colab/`, `build_bundle.py` in `rerun_cifar10c_15types/colab/`, `timing_cost_v1/run_timing.py`, `timing_cost_v2/run_end_to_end.py` | `experiments/kbound/cifar/resnet18_cifar.pt` |

    KB=experiments/kbound; W=$KB/replication_cifar10c_sources/checkpoints
    mkdir -p $KB/cifar $KB/replication_cifar10c_sources/colab/checkpoints
    cp $W/resnet18_cifar.pt $KB/cifar/
    cp $W/resnet18_seed10?.pt $KB/results/task1_independent_models_replication/
    cp $W/*.pt $KB/replication_cifar10c_sources/colab/checkpoints/

The release bundles already hold the weights in the right place. CIFAR-10 and CIFAR-10-C are not in this repository; see
[DATA.md](../../../../DATA.md).
