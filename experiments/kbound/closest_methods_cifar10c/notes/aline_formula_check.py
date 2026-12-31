"""Small checks of the ALine formulas as written in notes/aline.md.

This is our own code, written from the published equations (Baek et al., NeurIPS 2022, Eq. 3 to 6 and
Algorithm 1). It is NOT the implementation of the run. It only checks that the written steps are
consistent. It needs numpy and scipy, no data and no model.

  python3 aline_formula_check.py
"""
import itertools

import numpy as np
from scipy.special import ndtr, ndtri      # ndtr = Phi, ndtri = inverse of Phi (the probit transform)


def agreement(pred_a, pred_b):
    return float(np.mean(pred_a == pred_b))


def aline(pred_id, y_id, pred_ood, keep=None):
    """pred_id [n, m_id], pred_ood [n, m_ood]: predicted classes of n models. keep(agr_id, agr_ood) -> bool.

    Returns ALine-S and ALine-D estimates (accuracies), slope, bias, and the pairs used."""
    n = len(pred_id)
    acc_id = np.array([np.mean(p == y_id) for p in pred_id])
    pairs, x, y = [], [], []
    for j, k in itertools.combinations(range(n), 2):
        a_id, a_ood = agreement(pred_id[j], pred_id[k]), agreement(pred_ood[j], pred_ood[k])
        if keep is None or keep(a_id, a_ood):
            pairs.append((j, k)); x.append(ndtri(a_id)); y.append(ndtri(a_ood))
    x, y = np.array(x), np.array(y)
    slope, bias = np.polyfit(x, y, 1)                       # ordinary least squares with an intercept
    s = ndtr(slope * ndtri(acc_id) + bias)                  # ALine-S
    A = np.zeros((len(pairs), n)); b = np.zeros(len(pairs))
    for i, (j, k) in enumerate(pairs):
        A[i, j] = A[i, k] = 0.5
        b[i] = y[i] + slope * ((ndtri(acc_id[j]) + ndtri(acc_id[k])) / 2 - x[i])
    w = np.linalg.lstsq(A, b, rcond=None)[0]
    return s, ndtr(w), slope, bias, pairs, A, b


def check_exact_line():
    """If accuracy and agreement lie exactly on one probit line, ALine-D returns the true OOD accuracy."""
    rng = np.random.default_rng(1)
    n, a, b0 = 7, 0.8, -0.3
    acc_id = rng.uniform(0.6, 0.95, n)
    acc_ood = ndtr(a * ndtri(acc_id) + b0)
    pairs = list(itertools.combinations(range(n), 2))
    agr_id = rng.uniform(0.6, 0.97, len(pairs))
    agr_ood = ndtr(a * ndtri(agr_id) + b0)
    slope, bias = np.polyfit(ndtri(agr_id), ndtri(agr_ood), 1)
    A = np.zeros((len(pairs), n)); rhs = np.zeros(len(pairs))
    for i, (j, k) in enumerate(pairs):
        A[i, j] = A[i, k] = 0.5
        rhs[i] = ndtri(agr_ood[i]) + slope * ((ndtri(acc_id[j]) + ndtri(acc_id[k])) / 2 - ndtri(agr_id[i]))
    w = np.linalg.lstsq(A, rhs, rcond=None)[0]
    assert abs(slope - a) < 1e-9 and abs(bias - b0) < 1e-9
    assert np.allclose(ndtr(w), acc_ood, atol=1e-9)
    # closed form of the least-squares solution when all pairs are used (our algebra, not in the papers)
    s = np.zeros(n)
    for i, (j, k) in enumerate(pairs):
        s[j] += rhs[i]; s[k] += rhs[i]
    w_closed = 2.0 / (n - 2) * (s - rhs.sum() / (n - 1))
    assert np.allclose(w, w_closed, atol=1e-9)
    # ordered pairs (the sum over i != j of Eq. 4) give the same line as unordered pairs (Algorithm 1)
    x2, y2 = np.tile(ndtri(agr_id), 2), np.tile(ndtri(agr_ood), 2)
    assert np.allclose(np.polyfit(x2, y2, 1), [slope, bias])
    print("exact line: ALine-D returns the true accuracies; closed form agrees; ordered = unordered pairs")


def check_rank():
    """Unique solution needs: every group of models linked by kept pairs has a cycle of odd length."""
    def rank(n, pairs):
        A = np.zeros((len(pairs), n))
        for i, (j, k) in enumerate(pairs):
            A[i, j] = A[i, k] = 0.5
        return np.linalg.matrix_rank(A)
    assert rank(2, [(0, 1)]) == 1                                   # two models: not unique
    assert rank(3, [(0, 1), (0, 2), (1, 2)]) == 3                   # three models, all pairs: unique
    assert rank(3, [(0, 1), (1, 2)]) == 2                           # a chain: not unique
    assert rank(4, [(0, 1), (1, 2), (2, 3), (3, 0)]) == 3           # a cycle of even length: not unique
    assert rank(4, [(0, 1), (1, 2), (2, 0), (2, 3)]) == 4           # a triangle with a tail: unique
    assert rank(5, [(0, 1), (0, 2), (1, 2)]) == 3                   # two models without any pair: not unique
    print("rank: unique only if every linked group of models holds an odd cycle; a model without pairs is not estimated")


def check_simulated_models():
    """Simulated classifiers (labels with noise): the function runs, and estimates are finite numbers."""
    rng = np.random.default_rng(2)
    n, m, K = 12, 2000, 10
    y_id, y_ood = rng.integers(K, size=m), rng.integers(K, size=m)
    skill = rng.uniform(0.5, 0.95, n)
    def predict(y, p):
        wrong = rng.random(len(y)) > p
        return np.where(wrong, (y + rng.integers(1, K, len(y))) % K, y)
    pred_id = np.array([predict(y_id, p) for p in skill])
    pred_ood = np.array([predict(y_ood, 0.8 * p) for p in skill])
    s, d, slope, bias, pairs, A, b = aline(pred_id, y_id, pred_ood)
    assert np.isfinite(s).all() and np.isfinite(d).all() and len(pairs) == n * (n - 1) // 2
    true = np.array([np.mean(p == y_ood) for p in pred_ood])
    print(f"simulated models: slope {slope:.3f}, bias {bias:.3f}; mean absolute error "
          f"ALine-S {np.mean(np.abs(s - true)):.3f}, ALine-D {np.mean(np.abs(d - true)):.3f} "
          "(independent errors do not follow the published line; this only shows that the code runs)")
    # agreement of exactly 0 or 1 gives an infinite probit value: it must be handled before the fit
    assert np.isinf(ndtri(1.0)) and np.isinf(ndtri(0.0))
    print("probit of 0 or 1 is infinite: such pairs must be dropped or clipped before the fit")


if __name__ == "__main__":
    check_exact_line()
    check_rank()
    check_simulated_models()
    print("all checks passed")
