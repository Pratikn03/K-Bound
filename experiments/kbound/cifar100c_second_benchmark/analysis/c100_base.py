"""Shared parts of the CIFAR-100-C analysis: names and order of the grid, imports, intervals, the reading rule, worker processes.

Functions of the earlier analyses are imported and not changed: AB = analyze_baselines.py, AR = analyze_replication.py,
R4 = rule_comparison.py, s7 = s7_unseen_type_designs.py, E1 = e1_coverage_factorial.py, PUB = pub_scores.py, and the package kga.
Numbers in square brackets name sections of PLAN.md.
"""
from __future__ import annotations

import hashlib
import importlib
import math
import pickle
import sys
from fractions import Fraction
from multiprocessing import get_context
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
KB = STUDY.parent
sys.path[:0] = [str(HERE), str(KB / "published_baselines_cifar10c/analysis")]
import analyze_baselines as AB  # noqa: E402

AR, R4, PUB = AB.AR, AB.R4, AB.PUB
s7, E1, CI, REPO = AR.s7, AR.E1, AR.CI, AR.REPO
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from kga.calibration_value import exact_radius, semantic_group  # noqa: E402,F401  (used by the other modules)
from kga.crossfit import _stable_order, controlled_grid_crossfit  # noqa: E402,F401

# ---- the grid [A2, F1]
TYPES = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "snow", "frost", "fog",
         "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
NUMBER = {t: i for i, t in enumerate(TYPES)}
FAMILIES = {"noise": TYPES[:3], "blur": TYPES[3:7], "weather": TYPES[7:11], "digital": TYPES[11:]}
FAMILY = {t: f for f, v in FAMILIES.items() for t in v}
SEVERITIES = (1, 5)
BATCH = {"large_iid": 200, "small": 16, "tiny": 8}
MIXES, STRENGTHS, REPEATS = ("iid", "imbalanced", "single_class"), ("mild", "aggressive"), ("r0", "r1")
ALL_SETTINGS = [f"{b}|{k}|{a}|{r}" for b in BATCH for k in MIXES for a in STRENGTHS for r in REPEATS]
SETTINGS = [x for x in ALL_SETTINGS if not x.startswith("large_iid|imbalanced")]
BLOCKS = [(t, s) for t in TYPES for s in SEVERITIES]
BLOCK_NAMES = [f"{t}_s{s}" for t, s in BLOCKS]
CONDITIONS = [f"{t}|s{s}|{x}" for t, s in BLOCKS for x in SETTINGS]
ALL_CONDITIONS = [f"{t}|s{s}|{x}" for t, s in BLOCKS for x in ALL_SETTINGS]
MODELS = ("resnet18_s201", "vgg16bn_s202")
MODEL_NAME = {"resnet18_s201": "ResNet-18", "vgg16bn_s202": "VGG-16 with batch normalization"}
SEEDS = (0, 1, 2, 3, 4)
CANDS = ("tent", "eata", "sar")
NAME = {"tent": "Tent", "eata": "EATA", "sar": "SAR", "poem": "POEM", "poem_basic": "POEM, basic loss", "bn": "Batch statistics only", "frozen": "Frozen model"}
Z_NAMES = list(R4.NAMES)
N_POOL, K_CLASSES = 2000, 100
assert (len(SETTINGS), len(CONDITIONS), len(ALL_CONDITIONS), AR.EVAL_IMAGES) == (32, 960, 1080, N_POOL)

# ---- fixed by the plan [A5, A7, A8, B1]
ALPHA, CAL_SHARE, SEED0 = 0.10, 0.30, 20261228
BOOT_SEED = {"tent": SEED0, "eata": SEED0 + 10, "sar": SEED0 + 20, "poem": SEED0 + 30, "condition": SEED0 + 30}
FEW = Fraction(1, 400)                                   # 0.25% of the cells
CFG = dict(trees=250, trees_b=100, forest=100, boot=20_000, divisions=20, cag_divisions=5, cag_images=2000, hgb=500, hgb_blend=200)      # smaller in a fast rehearsal only
assert E1.GBRT["A"] == dict(n_estimators=250, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0)
assert (AR.ALPHA, s7.ALPHA, s7.CAL_SHARE, R4.ALPHA) == (ALPHA, ALPHA, CAL_SHARE, ALPHA)


def configure(cfg):
    """Settings of this process. s7.fit and AR.job_u1 read the numbers of trees from E1.GBRT."""
    CFG.update(cfg)
    E1.GBRT["A"]["n_estimators"], E1.GBRT["B"]["n_estimators"] = CFG["trees"], CFG["trees_b"]


# ---- worker processes: a job is (module, function, arguments...)
def _work(job):
    return getattr(importlib.import_module(job[0]), job[1])(*job[2:])


class Pool:
    """map() keeps the order of the jobs. workers=0 runs in this process. With a cache folder a finished job is kept on disk under
    the hash of its input, of the zips, of the settings and of the code, so that a long analysis can be interrupted."""

    def __init__(self, workers=0, cache=None):
        self.pool = get_context("spawn").Pool(workers, configure, (dict(CFG),)) if workers else None
        self.cache = Path(cache) if cache else None
        self.inputs = []                                 # SHA-256 of the zips that are read: a job names a zip by its path only
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)
            self.code = sorted(AR.repository_files().items())          # with the imported files of the earlier analyses

    def _file(self, job):
        return self.cache / (hashlib.sha256(pickle.dumps((self.code, self.inputs, sorted(CFG.items()), job), protocol=4)).hexdigest() + ".pkl")

    def map(self, jobs, chunk=1):
        jobs = list(jobs)
        out, todo = [None] * len(jobs), list(range(len(jobs)))
        if self.cache:
            files = [self._file(j) for j in jobs]
            todo = [i for i in todo if not files[i].exists()]
            for i in set(range(len(jobs))) - set(todo):
                out[i] = pickle.loads(files[i].read_bytes())
        todo_jobs = [jobs[i] for i in todo]
        for i, r in zip(todo, self.pool.imap(_work, todo_jobs, chunk) if self.pool else map(_work, todo_jobs), strict=True):
            out[i] = r
            if self.cache:
                tmp = files[i].with_suffix(".tmp")
                tmp.write_bytes(pickle.dumps(r, protocol=4))
                tmp.replace(files[i])
        return out

    def __enter__(self):
        return self

    def __exit__(self, *a):
        if self.pool:
            self.pool.terminate()
            self.pool.join()


# ---- panels
def panel(records, cand, seeds, conditions=None):
    """Arrays of one candidate in the order stream seed, then grid [A5]. The fields are those of AR.panel."""
    pos = {c: i for i, c in enumerate(conditions or CONDITIONS)}
    rows = sorted((r for r in records if r["method"] == cand and r["stream_seed"] in seeds), key=lambda r: (r["stream_seed"], pos[r["condition"]]))
    col = lambda k: np.array([r[k] for r in rows], float)  # noqa: E731
    d = dict(B=col("B"), a0=col("a0"), aa=col("a_adapted"), Z=np.array([r["Z"] for r in rows], float).reshape(len(rows), 11),
             seed=np.array([r["stream_seed"] for r in rows], int), cond=np.array([r["condition"] for r in rows], str),
             ids=np.array([f"{cand}|seed={r['stream_seed']}|condition={r['condition']}" for r in rows], str))
    d["type"] = np.array([c.split("|")[0] for c in d["cond"]], str)
    d["group"] = np.array([semantic_group(c) for c in d["cond"]], str)
    d["finite"] = np.isfinite(d["Z"]).all(1)
    d["k"] = AR.benefit_images(d)                        # benefit in whole images of 2,000
    return d


def take(d, m):
    return {k: v[m] for k, v in d.items()}


def types_of(d):
    """The types of a panel in the order of A2."""
    return sorted(set(d["type"].tolist()), key=NUMBER.get)


# ---- decisions, per cell, in whole images
def decide(k, adapt):
    """adapt: decisions [cells], or [divisions, cells], which are averaged for each cell [A7]."""
    a = np.atleast_2d(np.asarray(adapt, bool))
    up, down, bad, n = np.maximum(k, 0), np.maximum(-k, 0), k <= 0, len(a)
    share = a.sum(0)
    if n == 1:
        return dict(n=1, adapt=share, false=share * bad, harm=down * share, missed=up * (1 - share), regret=down * share + up * (1 - share))
    return dict(n=n, adapt=share / n, false=share * bad / n, harm=down * share / n, missed=up * (n - share) / n, regret=(down * share + up * (n - share)) / n)


def loss(q, w=1):
    """Missed benefit + w x harm; w = 1 is the regret [A8]."""
    return q["regret"] if w == 1 else q["missed"] + w * q["harm"]


def number(x):
    """A sum over cells: whole if it is whole."""
    x = float(x)
    return int(round(x)) if abs(x - round(x)) < 1e-9 else x


def points(total, cells):
    return 100 * float(total) / (N_POOL * int(cells))


def interval(types, diff, seed, scale=100 / N_POOL, order=None):
    """[A5] Interval of the mean over types. diff: a number for each cell, in images (scale 100 / 2,000: percentage points) or as 0/1
    (scale 100: per cent of the cells). Types have equal numbers of cells, so sums stand for means and ties are exact."""
    order = order or sorted(set(types.tolist()), key=NUMBER.get)
    size = {int((types == t).sum()) for t in order}
    assert len(size) == 1 and sum(size) * len(order) == len(diff), "types have unequal numbers of cells"
    e = np.array([math.fsum(diff[types == t].tolist()) for t in order])
    to = scale * len(order) / len(diff)
    lo, hi = (to * v for v in CI.cluster_bootstrap_ci(e, n_boot=CFG["boot"], seed=seed, ci_level=0.95)["ci"])
    half = float(stats.t.ppf(0.975, len(e) - 1) * e.std(ddof=1) / math.sqrt(len(e)))
    t = [to * (float(e.mean()) - half), to * (float(e.mean()) + half)]
    side = lambda c: 1 if c[0] > 0 else -1 if c[1] < 0 else 0  # noqa: E731
    both = side((lo, hi)) if side((lo, hi)) == side(t) else 0
    return dict(mean=scale * math.fsum(e.tolist()) / len(diff), bootstrap95=[lo, hi], t95=t, bootstrap_seed=seed, bootstrap_excludes_zero=side((lo, hi)) != 0,
                resolved=both != 0, side=both, by_type={k: to * float(v) for k, v in zip(order, e, strict=True)})


BETTER, WORSE, TRADE, NONE = "gate better", "other rule better", "trade-off", "no resolved difference"


def reading(loss_side, false_side):
    """[A8] Sides of 'other rule minus gate' for the loss and for the share of false ADAPT: 1 = the gate is lower, resolved."""
    s = {loss_side, false_side}
    return TRADE if {1, -1} <= s else BETTER if 1 in s else WORSE if -1 in s else NONE


def compare(d, other, gate, seed, w=1):
    """Other rule against the gate on the same cells: difference in the loss and in the share of false ADAPT, each with both intervals."""
    a = interval(d["type"], loss(other, w) - loss(gate, w), seed)
    b = interval(d["type"], other["false"] - gate["false"], seed, scale=100)
    return dict(harm_weight=w, loss_difference_pp=a, false_adapt_difference_pct=b, verdict=reading(a["side"], b["side"]))


def summary(d, q):
    n = len(d["k"])
    return dict(cells=n, adapt=number(q["adapt"].sum()), false_adapt=number(q["false"].sum()), false_adapt_pct=100 * float(q["false"].sum()) / n,
                regret_pp=points(q["regret"].sum(), n), harm_pp=points(q["harm"].sum(), n), missed_benefit_pp=points(q["missed"].sum(), n),
                regret_images=number(q["regret"].sum()))


def cut(d, score, gate_adapt):
    """[A8, B1] The ranking of a score, cut so that it adapts as many cells of each stream seed as the gate. Equal scores: grid order.
    A score that is not finite comes last."""
    out = np.zeros(len(score), bool)
    s = np.where(np.isfinite(score), score, -np.inf)
    for seed in sorted(set(d["seed"].tolist())):
        i = np.flatnonzero(d["seed"] == seed)
        out[i[np.argsort(-s[i], kind="stable")][:int(gate_adapt[i].sum())]] = True
    return out


def sha_file(path):
    return AR.sha256_file(path)
