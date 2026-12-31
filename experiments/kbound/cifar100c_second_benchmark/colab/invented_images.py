"""Invented images with 100 classes, made in memory. Rehearsals only; no number computed on them means anything.

Every class has its own coarse colour pattern. A "corruption type" adds noise and changes the contrast. So a small
network can learn the classes in a short time and all parts of the run can be tried without any image file.
"""
import numpy as np


def _patterns(classes):
    rng = np.random.default_rng(7)
    return np.kron(rng.integers(60, 196, (classes, 8, 8, 3)), np.ones((1, 4, 4, 1)))


def clean(classes, train):
    per = 500 if train else 100
    rng = np.random.default_rng(11 if train else 13)
    y = rng.permutation(np.repeat(np.arange(classes), per))
    x = np.empty((len(y), 32, 32, 3), np.uint8)
    p = _patterns(classes)
    for i in range(0, len(y), 5000):
        block = p[y[i:i + 5000]]
        x[i:i + 5000] = np.clip(block + 90 * rng.standard_normal(block.shape, np.float32), 0, 255)
    return x, y


def corrupted(classes, type_number, severity):
    """10,000 images of one type and severity, by image number, like one severity block of a type file."""
    x, y = clean(classes, False)
    rng = np.random.default_rng([17, type_number, severity])
    strength = severity * (6 + type_number)
    out = (x.astype(np.float32) - 128) * (1 - 0.1 * severity) + 128 + strength * rng.standard_normal(x.shape, np.float32)
    return np.clip(out, 0, 255).astype(np.uint8), y
