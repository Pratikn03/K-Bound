"""The networks of the two source models (PLAN.md, A1).

resnet18   the generator's own make_cifar_resnet
vgg16bn    VGG-16 with batch normalization: the convolution part of torchvision, unchanged, cut into five pieces
           after each max-pooling, and one linear layer. The names layer1 to layer4 and fc are those of ResNet-18,
           so AETTA (dropout after layer1 to layer4) and the embeddings (input of fc) use the same code.
"""


def make_vgg16bn(G, num_classes):
    nn = G.nn

    class VGG16BN(nn.Module):
        def __init__(self):
            super().__init__()
            pieces, piece = [], []
            for layer in G.tv.models.vgg16_bn(weights=None).features:
                piece.append(layer)
                if isinstance(layer, nn.MaxPool2d):
                    pieces.append(nn.Sequential(*piece))
                    piece = []
            if len(pieces) != 5 or piece:
                raise RuntimeError("torchvision builds VGG-16 in another way than expected")
            self.stem, self.layer1, self.layer2, self.layer3, self.layer4 = pieces
            self.fc = nn.Linear(512, num_classes)

        def forward(self, x):
            x = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))
            return self.fc(x.flatten(1))

    return VGG16BN()


def make_tiny(G, num_classes, residual):
    """Rehearsals only: a very small network with the same names and with 512 numbers in front of fc."""
    nn = G.nn

    def piece(a, b, stride):
        return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU())

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem, self.layer1 = piece(3, 8, 4), piece(8, 16, 2)
            self.layer2, self.layer3 = piece(16, 16, 1), piece(16, 16, 1)
            self.layer4 = nn.Sequential(nn.Conv2d(16, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU())
            self.fc = nn.Linear(512, num_classes)

        def forward(self, x):
            x = self.layer1(self.stem(x))
            x = x + self.layer2(x) if residual else self.layer2(x)
            return self.fc(self.layer4(self.layer3(x)).flatten(1))

    return Tiny()


def build(G, network, num_classes, tiny=False):
    """A new model on the CPU with random weights (the torch seed must be set before)."""
    if tiny:
        return make_tiny(G, num_classes, network == "resnet18")
    if network == "resnet18":
        return G.make_cifar_resnet(num_classes)
    if network == "vgg16bn":
        return make_vgg16bn(G, num_classes)
    raise ValueError(network)
