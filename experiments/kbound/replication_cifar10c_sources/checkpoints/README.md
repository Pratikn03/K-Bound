# Weights of the three CIFAR-10 source models

ResNet-18 models for CIFAR-10, trained for this project. They are the source models of the main
CIFAR-10-C panel (`resnet18_cifar.pt`, called M0 in the protocol) and of the replication on two further
source models (`resnet18_seed101.pt` and `resnet18_seed102.pt`, called M101 and M102).

| File | Model | SHA-256 |
|---|---|---|
| `resnet18_cifar.pt` | M0, the original source model | `43333456a795bbe679966c14812f9964d8b3bf060d30ca2b3d5051cb8c9d7491` |
| `resnet18_seed101.pt` | M101 | see `../protocol/PROTOCOL_DRAFT.md` |
| `resnet18_seed102.pt` | M102 | see `../protocol/PROTOCOL_DRAFT.md` |

The protocol in `../protocol/` gives the checksums, the clean accuracy and the training recipe of each
model. For M0 no training log was found; its recipe is inferred there. The same file `resnet18_cifar.pt`
is the model used by the runs in `published_baselines_cifar10c/` and `rerun_cifar10c_15types/`.

The run scripts expect the weights in a folder `checkpoints/` next to them (see `../colab/run_replication.py`).
CIFAR-10 and CIFAR-10-C are not in this repository.
