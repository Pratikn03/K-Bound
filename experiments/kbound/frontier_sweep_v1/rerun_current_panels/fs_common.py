"""
fs_common.py -- shared machinery for the beta-sweep frontier test (fix-queue item 14).

Design rule enforced mechanically in this file
----------------------------------------------
`B`, `a_oracle`, `oracle_action`, `regime` are LABELS.  They are loaded into a
separate `labels` dict that is *never* passed to any feature builder or any
estimator's X.  `load_cells()` returns feature dicts that literally do not
contain those keys (see `LABEL_KEYS` and `_split_record`), so an auditor can
grep this file and confirm the evidence channel is label-free by construction.

Everything is seeded.  No network.  numpy/scipy/sklearn only.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy.stats import beta as beta_dist

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
CIFAR_GLOB = os.path.join(
    REPO,
    "experiments/kbound/results/reconciled_panels_v1/source/cifar10c/"
    "per_condition_cifar10c_{m}_seed{s}.json",
)
INET_GLOB = os.path.join(
    REPO,
    "experiments/kbound/results/reconciled_panels_v1/source/imagenetc/"
    "per_condition_imagenetc_{m}_seed{s}.json",
)
METHODS = ("tent", "eata", "sar")
SEEDS = (0, 1, 2, 3, 4)

DATASETS = {
    "cifar10c": dict(path=CIFAR_GLOB, methods=METHODS, seeds=SEEDS),
    "imagenetc": dict(path=INET_GLOB, methods=METHODS, seeds=SEEDS),
}

# ----------------------------------------------------------------------------
# The label firewall
# ----------------------------------------------------------------------------
LABEL_KEYS = ("B", "a_oracle", "oracle_action", "regime")
#: fields that are legitimate label-free deployment observables
Z_NAMES = [
    "pre_entropy", "pre_conf", "pre_pbal", "post_entropy", "post_conf",
    "post_pbal", "pbal_drop", "entropy_drop", "frac_highconf",
    "marginal_KL", "update_norm",
]

# condition token vocabularies (order differs between the two benchmarks, so we
# parse by token membership, not by position)
_SEVERITIES = {"s1", "s2", "s3", "s4", "s5"}
_BATCH = {"large_iid", "large", "small", "tiny"}
_PROTOCOL = {"iid", "imbalanced", "single_class"}
_STRENGTH = {"mild", "aggressive"}


@dataclass
class Cell:
    """One (condition, method, seed) evaluation cell."""

    # ---- label-free deployment observables -------------------------------
    dataset: str
    method: str
    seed: int
    condition: str
    corruption: str
    severity: str
    batch: str
    protocol: str
    strength: str
    rep: str
    z: np.ndarray                 # 11-dim label-free evidence
    b_hat: float                  # KGA plug-in estimate (label-free at deploy)
    eps_conformal: float          # KGA conformal radius (pre-calibrated)
    kga_decision: str             # the shipped empirical rule's action
    # ---- LABELS: evaluation only, never an input --------------------------
    labels: dict = field(repr=False, default_factory=dict)

    @property
    def delta(self) -> float:
        """True adaptation benefit.  EVALUATION ONLY."""
        return float(self.labels["B"])

    @property
    def oracle(self) -> str:
        """EVALUATION ONLY."""
        return "ADAPT" if self.delta > 0 else "FREEZE"


def _parse_condition(cond: str) -> dict:
    toks = cond.split("|")
    out = dict(corruption=toks[0], severity="?", batch="?", protocol="?",
               strength="?", rep="r0")
    for t in toks[1:]:
        if t in _SEVERITIES:
            out["severity"] = t
        elif t in _BATCH:
            out["batch"] = t
        elif t in _PROTOCOL:
            out["protocol"] = t
        elif t in _STRENGTH:
            out["strength"] = t
        elif t.startswith("r") and t[1:].isdigit():
            out["rep"] = t
    return out


def _split_record(rec: dict, dataset: str) -> Cell:
    labels = {k: rec.get(k) for k in LABEL_KEYS}
    assert rec["Z_names"] == Z_NAMES, "unexpected Z layout"
    meta = _parse_condition(rec["condition"])
    return Cell(
        dataset=dataset,
        method=rec["method"],
        seed=int(rec["seed"]),
        condition=rec["condition"],
        z=np.asarray(rec["Z"], dtype=float),
        b_hat=float(rec["b_hat"]),
        eps_conformal=float(rec["eps_conformal"]),
        kga_decision=str(rec["kga_decision"]),
        labels=labels,
        **meta,
    )


def load_cells(dataset: str) -> list[Cell]:
    spec = DATASETS[dataset]
    cells: list[Cell] = []
    for m in spec["methods"]:
        for s in spec["seeds"]:
            with open(spec["path"].format(m=m, s=s)) as fh:
                blob = json.load(fh)
            for rec in blob["records"]:
                cells.append(_split_record(rec, dataset))
    return cells


# ----------------------------------------------------------------------------
# Evidence features for M  (ATC / DoC family -- all label-free)
# ----------------------------------------------------------------------------
IDX = {n: i for i, n in enumerate(Z_NAMES)}


def phi_doc(Z: np.ndarray) -> np.ndarray:
    """Difference-of-confidences: the 1-D ATC-family statistic."""
    return (Z[:, IDX["post_conf"]] - Z[:, IDX["pre_conf"]])[:, None]


def phi_atc4(Z: np.ndarray) -> np.ndarray:
    """The four ATC ingredients named in the K-Bound evidence vector."""
    return np.column_stack([
        Z[:, IDX["post_conf"]] - Z[:, IDX["pre_conf"]],
        Z[:, IDX["entropy_drop"]],
        Z[:, IDX["frac_highconf"]],
        Z[:, IDX["marginal_KL"]],
    ])


def phi_full(Z: np.ndarray) -> np.ndarray:
    """All 11 label-free evidence coordinates."""
    return Z.copy()


FEATURE_MAPS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "doc": phi_doc,
    "atc4": phi_atc4,
    "full": phi_full,
}


# ----------------------------------------------------------------------------
# M estimators.  All are fit on a *disjoint* set of cells from the ones scored.
# ----------------------------------------------------------------------------
def _fit_linear(X, y, ridge=1e-6, seed=0):
    from sklearn.linear_model import Ridge
    mdl = Ridge(alpha=ridge, fit_intercept=True, random_state=None)
    mdl.fit(X, y)
    return mdl


def _fit_gbm(X, y, seed=0):
    from sklearn.ensemble import GradientBoostingRegressor
    mdl = GradientBoostingRegressor(
        n_estimators=200, max_depth=2, learning_rate=0.05,
        subsample=0.9, random_state=seed,
    )
    mdl.fit(X, y)
    return mdl


M_ESTIMATORS = {
    "M_doc": dict(phi="doc", fit=_fit_linear),
    "M_atc4": dict(phi="atc4", fit=_fit_linear),
    "M_gbm": dict(phi="full", fit=_fit_gbm),
}


def crossfit_M(
    cells: list[Cell],
    fold_of: Callable[[Cell], Any],
    estimator: str,
    seed: int = 0,
) -> tuple[np.ndarray, dict]:
    """Out-of-fold M for every cell.

    `fold_of(cell)` returns the fold id.  A cell is scored by a model fit only
    on cells in *other* folds.  The regression target is the realized benefit
    on the TRAINING folds only -- this is the labeled dev/calibration data a
    deployer is assumed to have (same assumption KGA's own b_hat makes).  No
    cell ever contributes its own label to its own M.
    """
    spec = M_ESTIMATORS[estimator]
    phi = FEATURE_MAPS[spec["phi"]]
    Z = np.stack([c.z for c in cells])
    X = phi(Z)
    y = np.array([c.delta for c in cells])          # training target only
    folds = np.array([str(fold_of(c)) for c in cells])
    M = np.full(len(cells), np.nan)
    info = {"folds": sorted(set(folds.tolist())), "n_per_fold": {}}
    for f in info["folds"]:
        te = folds == f
        tr = ~te
        info["n_per_fold"][f] = int(te.sum())
        if tr.sum() < 20:
            continue
        mdl = spec["fit"](X[tr], y[tr], seed=seed)
        M[te] = mdl.predict(X[te])
    return M, info


def holdout_M(
    cells: list[Cell],
    is_calib: Callable[[Cell], bool],
    estimator: str,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit M on the calibration (source-like) cells, score the complement.

    Returns (M, scored_mask, info).  M on calibration cells is filled with a
    *nested* leave-one-corruption-out cross-fit so that beta can be derived
    from honest dev residuals without a cell seeing its own label.
    """
    spec = M_ESTIMATORS[estimator]
    phi = FEATURE_MAPS[spec["phi"]]
    Z = np.stack([c.z for c in cells])
    X = phi(Z)
    y = np.array([c.delta for c in cells])
    calib = np.array([bool(is_calib(c)) for c in cells])
    M = np.full(len(cells), np.nan)

    mdl = spec["fit"](X[calib], y[calib], seed=seed)
    M[~calib] = mdl.predict(X[~calib])

    # nested cross-fit inside the calibration pool (for the beta derivation)
    fam = np.array([c.corruption for c in cells])
    for f in sorted(set(fam[calib].tolist())):
        te = calib & (fam == f)
        tr = calib & (fam != f)
        if tr.sum() < 20:
            continue
        m2 = spec["fit"](X[tr], y[tr], seed=seed)
        M[te] = m2.predict(X[te])

    info = dict(n_calib=int(calib.sum()), n_scored=int((~calib).sum()))
    return M, ~calib, info


# ----------------------------------------------------------------------------
# Decision rules
# ----------------------------------------------------------------------------
def population_rule(M: np.ndarray, beta: float) -> np.ndarray:
    a = np.full(len(M), "ABSTAIN", dtype=object)
    a[M > beta] = "ADAPT"
    a[M < -beta] = "FREEZE"
    return a


def empirical_rule(cells: list[Cell]) -> np.ndarray:
    return np.array([c.kga_decision for c in cells], dtype=object)


def const_rule(n: int, action: str) -> np.ndarray:
    return np.full(n, action, dtype=object)


# ----------------------------------------------------------------------------
# Evaluation (uses labels -- this is the ONLY place labels are read)
# ----------------------------------------------------------------------------
def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else beta_dist.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta_dist.ppf(1 - alpha / 2, k + 1, n - k)
    return (float(lo), float(hi))


def evaluate(actions: np.ndarray, delta: np.ndarray) -> dict:
    """All metrics for one rule on one set of cells.  ABSTAIN defaults to FREEZE."""
    n = len(delta)
    eff = np.where(actions == "ADAPT", "ADAPT", "FREEZE")
    oracle = np.where(delta > 0, "ADAPT", "FREEZE")

    regret_i = np.where(eff == "FREEZE", np.maximum(delta, 0.0),
                        np.maximum(-delta, 0.0))
    regret = float(regret_i.mean())

    is_adapt = actions == "ADAPT"
    is_freeze = actions == "FREEZE"
    committed = is_adapt | is_freeze

    fa_k = int(np.sum(is_adapt & (delta <= 0)))
    fa_u = fa_k / n
    fa_c = fa_k / max(int(is_adapt.sum()), 1) if is_adapt.sum() else float("nan")
    ff_k = int(np.sum(is_freeze & (delta > 0)))
    ff_u = ff_k / n
    ff_c = ff_k / max(int(is_freeze.sum()), 1) if is_freeze.sum() else float("nan")

    correct_commit = int(np.sum(committed & (eff == oracle)))
    commit_acc = correct_commit / max(int(committed.sum()), 1) if committed.sum() else float("nan")

    return dict(
        n=n,
        yield_=float(committed.mean()),
        n_adapt=int(is_adapt.sum()),
        n_freeze=int(is_freeze.sum()),
        n_abstain=int(n - committed.sum()),
        regret=regret,
        regret_i_mean_abs_delta=float(np.abs(delta).mean()),
        FA_u=fa_u, FA_u_ci=clopper_pearson(fa_k, n),
        FA_c=fa_c, FA_c_ci=clopper_pearson(fa_k, int(is_adapt.sum())),
        FF_u=ff_u, FF_u_ci=clopper_pearson(ff_k, n),
        FF_c=ff_c, FF_c_ci=clopper_pearson(ff_k, int(is_freeze.sum())),
        commit_acc=commit_acc,
        commit_acc_ci=clopper_pearson(correct_commit, int(committed.sum())),
    )


def cluster_bootstrap_multi(
    actions: np.ndarray,
    delta: np.ndarray,
    cluster_ids: np.ndarray,
    keys: tuple[str, ...] = ("regret", "yield_", "FA_u", "FA_c", "commit_acc"),
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """Cluster bootstrap: resample whole clusters with replacement, recompute
    every metric in `keys` on each draw, return percentile CIs."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(cluster_ids)
    idx_by_c = [np.flatnonzero(cluster_ids == c) for c in uniq]
    acc = {k: [] for k in keys}
    for _ in range(n_boot):
        draw = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([idx_by_c[j] for j in draw])
        ev = evaluate(actions[idx], delta[idx])
        for k in keys:
            v = ev[k]
            if np.isfinite(v):
                acc[k].append(v)
    out = {"n_clusters": int(len(uniq))}
    for k in keys:
        v = acc[k]
        out[k + "_ci"] = ([float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                          if v else [float("nan"), float("nan")])
    return out


def auc(scores: np.ndarray, positive: np.ndarray) -> float:
    """Mann-Whitney AUC of `scores` against a binary label, tie-safe."""
    pos = scores[positive]
    neg = scores[~positive]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    from scipy.stats import rankdata
    allv = np.concatenate([pos, neg])
    r = rankdata(allv)
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
