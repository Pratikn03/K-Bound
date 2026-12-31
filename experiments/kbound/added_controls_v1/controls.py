"""The two controls of DESIGN.md. Benefits k are whole numbers of images; `images` is the size of the evaluation pool."""
from __future__ import annotations

import numpy as np

N_DRAWS, SEED = 10_000, 0
TOLERANCES_PP = (0, 0.1, 0.25, 0.5, 1, 2, 5)
MEASURES = ("regret_pp", "harm_pp_cells", "wrong")


def score(k, adapt, images):
    """Measures of one set of adapted cells."""
    k, adapt = np.asarray(k, np.int64), np.asarray(adapt, bool)
    harm, missed = int(-k[adapt & (k < 0)].sum()), int(k[~adapt & (k > 0)].sum())
    n_a, wrong = int(adapt.sum()), int((adapt & (k <= 0)).sum())
    pp = 100 / images
    return dict(adapt=n_a, wrong=wrong, wrong_share_of_adapt_pct=100 * wrong / n_a if n_a else None, harm_pp_cells=harm * pp,
                missed_pp_cells=missed * pp, regret_pp=(harm + missed) * pp / len(k), _images=(harm + missed, harm, wrong))


def random_gate(k, adapt, images, draws=N_DRAWS, seed=SEED, block=500):
    """Control A."""
    k, adapt = np.asarray(k, np.int64), np.asarray(adapt, bool)
    n, n_a = len(k), int(adapt.sum())
    gate = score(k, adapt, images)
    benefit = np.maximum(k, 0).sum()
    rng, out = np.random.default_rng(seed), []
    for start in range(0, draws, block):
        pick = k[np.argsort(rng.random((min(block, draws - start), n)), axis=1)[:, :n_a]]
        out.append(np.stack([benefit - pick.sum(1), -np.minimum(pick, 0).sum(1), (pick <= 0).sum(1)]))
    x = np.concatenate(out, axis=1)                                           # regret (summed), harm, wrong; in images and cells
    best = np.zeros(n, bool)
    best[np.argsort(-k, kind="stable")[:n_a]] = True
    unit = (100 / images / n, 100 / images, 1.0)
    res = dict(cells=n, adapt=n_a, draws=draws, seed=seed, gate=gate, best_same_size=score(k, best, images), random={},
               closed_form_mean=dict(regret_pp=float((benefit - n_a * k.sum() / n) * unit[0]), harm_pp_cells=float(-np.minimum(k, 0).sum() * n_a / n * unit[1]),
                                     wrong=float((k <= 0).sum() * n_a / n)))
    for i, m in enumerate(MEASURES):
        lo, hi = np.percentile(x[i], [2.5, 97.5])
        good = int((x[i] <= gate["_images"][i]).sum())
        res["random"][m] = dict(mean=float(x[i].mean() * unit[i]), range95=[float(lo * unit[i]), float(hi * unit[i])], min=float(x[i].min() * unit[i]),
                                draws_at_least_as_good=good, share_at_least_as_good=good / draws)
    return res


def tolerance_rule(p, r, t_pp):
    with np.errstate(invalid="ignore"):
        return p - r > -t_pp / 100


def point_rule(p):
    with np.errstate(invalid="ignore"):
        return p > 0


def tolerance_sweep(k, p, r, images):
    """Control B. p and r as fractions of accuracy."""
    rows = []
    for t in TOLERANCES_PP:
        a = tolerance_rule(p, r, t)
        rows.append(dict(rule=f"t={t:g}", t_pp=t, **score(k, a, images), adapted_with_B_at_most_minus_t=int((a & (100 * np.asarray(k) <= -t * images)).sum())))
    rows.append(dict(rule="point", t_pp=None, **score(k, point_rule(p), images), adapted_with_B_at_most_minus_t=None))
    return rows
