"""MORPHEUS-style features of the frozen model on one set of images (METHODS.md, 2.2). numpy only.

The paper gives no formula, so these are our readings. Predicted classes take the place of labels. No label of a
scored image is used; `class_mean` comes from clean training images.
"""
import math

import numpy as np

NAMES = ["ENT", "NC1_app", "NC1_text", "NC2a", "NC2b", "NC3", "NC4", "NC5"]


def _entropy(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    return -(p * np.log(np.where(p > 0, p, 1.0))).sum(axis=1)


def features(logits, embedding, weight, class_mean):
    """logits [N, K], embedding [N, 512], weight [K, 512] of the last layer, class_mean [K, 512].

    Returns n, k (predicted classes that occur), classes_with_one_image and the eight numbers.
    A number that is not defined for this set is NaN."""
    Z, H = np.asarray(logits, np.float64), np.asarray(embedding, np.float64)
    W, S = np.asarray(weight, np.float64), np.asarray(class_mean, np.float64)
    out = {"n": int(len(Z)), "k": 0, "classes_with_one_image": 0, **{x: math.nan for x in NAMES}}
    if not (np.isfinite(Z).all() and np.isfinite(H).all()):
        return out
    classes, member, counts = np.unique(Z.argmax(axis=1), return_inverse=True, return_counts=True)
    member = member.ravel()
    n, k = len(Z), len(classes)
    out["k"], out["classes_with_one_image"] = int(k), int((counts == 1).sum())
    means = np.zeros((k, H.shape[1]))
    np.add.at(means, member, H)
    means /= counts[:, None]
    mu = H.mean(axis=0)
    M = means - mu                                               # rows: mu_c - mu
    inside = H - means[member]                                   # h_i - mu_c(i)
    out["ENT"] = float(_entropy(Z).mean())
    out["NC1_text"] = float(np.abs(H).sum(axis=1).mean())
    square = (H ** 2).sum(axis=1)[:, None] - 2.0 * H @ means.T + (means ** 2).sum(axis=1)[None]
    out["NC4"] = float((square.argmin(axis=1) == member).mean())
    norm_mu = np.linalg.norm(mu)
    if norm_mu > 0:
        out["NC5"] = float(np.abs(S @ mu / (np.linalg.norm(S, axis=1) * norm_mu)).mean())
    size = np.linalg.norm(M)
    if k < 2 or size == 0:
        return out
    # trace(Sw pinv(Sb)) / k with Sb = M^T M / k: the eigenvalues of Sb are s^2 / k
    _, s, V = np.linalg.svd(M, full_matrices=False)
    use = s ** 2 > 1e-10 * s[0] ** 2
    out["NC1_app"] = float((((inside @ V[use].T) / s[use]) ** 2).sum() / n)
    lengths = np.linalg.norm(M, axis=1)
    out["NC2a"] = float(lengths.std() / lengths.mean())
    WP = W[classes]
    out["NC3"] = float(np.linalg.norm(WP / np.linalg.norm(WP) - M / size))
    if k >= 3 and (lengths > 0).all():
        unit = M / lengths[:, None]
        pairs = np.triu_indices(k, 1)
        out["NC2b"] = float(np.abs((unit @ unit.T)[pairs] + 1.0 / (k - 1)).mean())
    return out
