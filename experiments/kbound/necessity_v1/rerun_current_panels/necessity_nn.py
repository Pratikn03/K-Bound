#!/usr/bin/env python3
"""
necessity_nn.py  --  Empirical search for lem:nonid witnesses in real TTA deployments.

CLAIM UNDER TEST
----------------
lem:nonid (non-identifiability) says: when |M| < beta, two laws exist whose label-free
evidence is matched but whose realized benefit has opposite sign.  The lemma is proved by
a two-point construction.  This script asks whether such pairs occur *in the real data*:
pairs of deployment cells whose 11-dim label-free evidence Z is statistically
indistinguishable given the measured sampling variability of Z, but whose realized benefit
B has resolvably opposite sign.

DESIGN
------
Unit of analysis
    A *cell* is one realized deployment: (benchmark, method, condition, seed).
    A *group* is one deployment LAW: (benchmark, method, condition-modulo-replicate).
    CIFAR-10-C groups have 10 members (5 seeds x 2 stream replicates r0/r1);
    ImageNet-C groups have 5 members (5 seeds).  Members of a group are i.i.d. draws
    from the same law, so within-group scatter *is* the sampling noise of Z and of B.

Evidence coordinates
    Z is nominally 11-dim but has TWO EXACT linear redundancies (verified numerically):
        entropy_drop = pre_entropy - post_entropy      (max abs residual 0.0)
        pbal_drop    = pre_pbal    - post_pbal         (max abs residual 0.0)
    so Z spans a 9-dim space.  We drop the two derived coordinates; keeping them makes
    every covariance of Z exactly singular.

Variance stabilisation
    Raw Z coordinates are wildly heteroscedastic across groups (within-group sd of
    update_norm varies by ~400x between the 10th and 90th percentile group).  We apply
    monotone variance-stabilising transforms -- log for positive unbounded coordinates
    (entropies, marginal_KL, update_norm), logit for [0,1] coordinates (confidences,
    probability balance, frac_highconf) -- which reduces the spread of within-group sd
    to 2.4x-11x for eight of the nine coordinates (update_norm remains 130x).  Residual
    heteroscedasticity is handled by the *pair-specific* noise floor below, not by the
    global metric.

Metric
    Mahalanobis in the transformed 9-dim space, whitened by the POOLED WITHIN-GROUP
    covariance S_w (pooled over all groups of the benchmark; 5832 d.o.f. on CIFAR-10-C,
    108 on ImageNet-C).  S_w is the covariance of the *sampling noise* of Z, not the
    covariance of Z across deployments, so a distance of 1 means "one noise sd".  Under
    an exactly-Gaussian homoscedastic noise model, two independent draws from the same
    law would satisfy d^2 ~ 2*chi2_9, i.e. E[d] ~ 4.24.  We do not rely on that; the
    floor is measured.

Noise floor (the crux)
    GLOBAL FLOOR: the empirical distribution of d over all within-group pairs -- pairs
    that are known to come from the same law.  Reported at q05/q25/q50/q95/max.
    PAIR-SPECIFIC FLOOR: for a candidate pair (i,j) from groups g_i != g_j, the reference
    set is the union of the within-group distances of g_i and of g_j (45+45 on CIFAR,
    10+10 on ImageNet-C), computed under the same global metric.  The pair is MATCHED at
    level q iff d_ij <= quantile_q of that reference set.  This is a nonparametric test
    of "these two deployments are no further apart in evidence space than two independent
    runs of either one of them", and it is immune to the residual heteroscedasticity
    because the reference noise is measured on exactly those two deployments.
    q = 0.95 is the formal non-rejection level (cannot reject same-law at 5%).
    q = 0.50 and q = 0.25 are strictly stronger ("closer than a typical same-law pair").

Benefit resolvability
    B is a LABEL (evaluation only).  A cell's benefit sign is called resolvable iff
        |B_i| >= 0.01                         (>= 1 accuracy point, non-trivial magnitude)
    and sign(B_i) == sign(mean B over its group)
    and the group mean B is significantly non-zero (two-sided t-test on the group's
        replicates at alpha=0.05).
    So the sign is a property of the LAW, not of the particular draw.  A looser variant
    (|B_i| >= 0.01 and |B_i| >= 2 * within-group sd of B) is reported alongside.

Nulls
    (1) PERMUTATION NULL: hold the matched-pair set fixed (it depends only on Z) and
        permute the cell -> (B, resolvability, group-B-statistics) assignment within
        benchmark x method.  This destroys any Z->B relation while preserving both
        marginals and the entire evidence geometry.  2000 permutations.
    (2) RANDOM-PAIR CONTROL: the opposite-sign rate over uniformly random cross-group
        pairs (no matching), same resolvability filter.

    NOTE ON DIRECTION.  For lem:nonid the scientifically relevant comparison is not
    "observed >> null".  If matching on Z carried information about the benefit sign, the
    matched-pair opposite-sign rate would fall BELOW the permutation null.  Observed ~=
    null means matching on label-free evidence buys nothing about the sign of the benefit,
    which is the maximal form of the non-identifiability.  Observed clearly below null
    would mean Z does constrain the sign, and then only the absolute existence count
    matters.  Both directions are reported with two-sided permutation p-values.

Stratification
    Everything is run SEPARATELY per benchmark (CIFAR-10-C, ImageNet-C) and the primary
    analysis restricts pairs to the SAME adaptation method, so that a matched pair differs
    only in the deployment condition.  Cross-method pairs are reported separately.
    Matched opposite-sign pairs are further classified by which condition axes differ.

Everything is seeded.
"""

import json
import glob
import os
import sys
import collections
import itertools
import numpy as np
from scipy import stats

SEED = 20260727
RNG = np.random.default_rng(SEED)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(os.path.dirname(OUT_DIR), os.pardir, "results", "reconciled_panels_v1", "source")
CIFAR_GLOB = os.path.join(_SRC, "cifar10c", "per_condition_cifar10c_*.json")
INC_GLOB = os.path.join(_SRC, "imagenetc", "per_condition_imagenetc_*_seed*.json")

N_PERM = 2000
MIN_ABS_B = 0.01          # 1 accuracy point
ALPHA_B = 0.05            # group-level t-test for the benefit sign
MATCH_QUANTILES = [0.25, 0.50, 0.95]
HEADLINE_Q = 0.95

Z_NAMES = ["pre_entropy", "pre_conf", "pre_pbal", "post_entropy", "post_conf",
           "post_pbal", "pbal_drop", "entropy_drop", "frac_highconf",
           "marginal_KL", "update_norm"]
KEEP = ["pre_entropy", "pre_conf", "pre_pbal", "post_entropy", "post_conf",
        "post_pbal", "frac_highconf", "marginal_KL", "update_norm"]   # 9 independent
KEEP_IDX = [Z_NAMES.index(n) for n in KEEP]

CIFAR_AXES = ["corruption", "severity", "batch_regime", "class_balance", "aggressiveness", "replicate"]
INC_AXES = ["corruption", "severity", "batch_regime", "aggressiveness", "class_balance"]


# ------------------------------------------------------------------ loading

def load(pattern, benchmark):
    recs = []
    files = sorted(glob.glob(pattern))
    assert files, f"no files for {pattern}"
    for f in files:
        d = json.load(open(f))
        assert d.get("benchmark", d["records"][0]["benchmark"]) == benchmark, f
        assert d["records"][0]["Z_names"] == Z_NAMES
        for r in d["records"]:
            recs.append(r)
    return recs, files


def cond_base(benchmark, condition):
    """Condition string with the stream-replicate index stripped (CIFAR only)."""
    p = condition.split("|")
    if benchmark == "cifar10c":
        assert len(p) == 6 and p[5].startswith("r"), condition
        return "|".join(p[:5])
    return condition


def verify_redundancy(Zraw):
    r1 = np.abs(Zraw[:, 7] - (Zraw[:, 0] - Zraw[:, 3])).max()
    r2 = np.abs(Zraw[:, 6] - (Zraw[:, 2] - Zraw[:, 5])).max()
    return float(r1), float(r2)


def transform(Zraw):
    """Variance-stabilising monotone transform of the 9 independent coordinates."""
    eps = 1e-6

    def logit(x):
        x = np.clip(x, eps, 1 - eps)
        return np.log(x / (1 - x))

    def lg(x):
        return np.log(np.maximum(x, 1e-8))

    cols = {
        "pre_entropy": lg(Zraw[:, 0]),
        "pre_conf": logit(Zraw[:, 1]),
        "pre_pbal": logit(Zraw[:, 2]),
        "post_entropy": lg(Zraw[:, 3]),
        "post_conf": logit(Zraw[:, 4]),
        "post_pbal": logit(Zraw[:, 5]),
        "frac_highconf": logit(Zraw[:, 8]),
        "marginal_KL": lg(Zraw[:, 9]),
        "update_norm": lg(Zraw[:, 10]),
    }
    return np.column_stack([cols[n] for n in KEEP])


# ------------------------------------------------------------------ core

class Bench:
    def __init__(self, name, recs):
        self.name = name
        self.recs = recs
        self.Zraw = np.array([r["Z"] for r in recs], dtype=float)
        self.B = np.array([r["B"] for r in recs], dtype=float)
        self.method = np.array([r["method"] for r in recs])
        self.seed = np.array([r["seed"] for r in recs])
        self.cond = np.array([r["condition"] for r in recs])
        self.base = np.array([cond_base(name, c) for c in self.cond])
        self.redundancy = verify_redundancy(self.Zraw)
        self.X = transform(self.Zraw)          # n x 9, transformed
        self.n, self.p = self.X.shape

        # groups = laws
        gmap = collections.defaultdict(list)
        for i in range(self.n):
            gmap[(self.method[i], self.base[i])].append(i)
        self.gkeys = sorted(gmap)
        self.gmembers = [np.array(gmap[k]) for k in self.gkeys]
        self.gid = np.empty(self.n, dtype=int)
        for gi, mem in enumerate(self.gmembers):
            self.gid[mem] = gi
        self.gsize = np.array([len(m) for m in self.gmembers])

        # pooled within-group covariance of the sampling noise
        S = np.zeros((self.p, self.p))
        dof = 0
        for mem in self.gmembers:
            C = self.X[mem] - self.X[mem].mean(0)
            S += C.T @ C
            dof += len(mem) - 1
        self.Sw = S / dof
        self.Sw_dof = dof
        ev = np.linalg.eigvalsh(self.Sw)
        self.Sw_cond = float(ev.max() / ev.min())
        L = np.linalg.cholesky(self.Sw)
        self.U = np.linalg.solve(L, self.X.T).T        # whitened coordinates

        # group-level benefit statistics
        self.gB_mean = np.array([self.B[m].mean() for m in self.gmembers])
        self.gB_sd = np.array([self.B[m].std(ddof=1) for m in self.gmembers])
        self.gB_se = self.gB_sd / np.sqrt(self.gsize)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.gB_t = np.where(self.gB_se > 0, self.gB_mean / np.maximum(self.gB_se, 1e-300), 0.0)
        self.gB_p = np.array([2 * stats.t.sf(abs(t), df=max(g - 1, 1))
                              for t, g in zip(self.gB_t, self.gsize)])

        # per-cell resolvability of the benefit SIGN (labels: evaluation only)
        gi = self.gid
        self.resolvable = (
            (np.abs(self.B) >= MIN_ABS_B)
            & (np.sign(self.B) == np.sign(self.gB_mean[gi]))
            & (self.gB_p[gi] < ALPHA_B)
        )
        self.resolvable_loose = (
            (np.abs(self.B) >= MIN_ABS_B)
            & (np.abs(self.B) >= 2.0 * np.maximum(self.gB_sd[gi], 1e-12))
        )

        # within-group reference distances (the measured noise floor)
        self._floor_cache = {}
        self._fmat = {}
        self.gref = []
        for mem in self.gmembers:
            ii, jj = np.triu_indices(len(mem), 1)
            d = np.linalg.norm(self.U[mem[ii]] - self.U[mem[jj]], axis=1)
            self.gref.append(np.sort(d))
        self.all_ref = np.sort(np.concatenate(self.gref))

    # -- floors -----------------------------------------------------------
    def global_floor(self):
        r = self.all_ref
        return {
            "n_same_law_pairs": int(r.size),
            "q05": float(np.quantile(r, 0.05)),
            "q25": float(np.quantile(r, 0.25)),
            "q50": float(np.quantile(r, 0.50)),
            "q95": float(np.quantile(r, 0.95)),
            "max": float(r.max()),
            "mean": float(r.mean()),
            "gaussian_reference_E_d": float(np.sqrt(2 * self.p)),
        }

    def pair_floor(self, gi, gj, q):
        key = (int(gi), int(gj), float(q))
        if key in self._floor_cache:
            return self._floor_cache[key]
        ref = np.concatenate([self.gref[gi], self.gref[gj]])
        v = float(np.quantile(ref, q))
        self._floor_cache[key] = v
        self._floor_cache[(int(gj), int(gi), float(q))] = v
        return v

    def floor_matrix(self, q):
        if q in self._fmat:
            return self._fmat[q]
        G = len(self.gkeys)
        F = np.zeros((G, G))
        for i in range(G):
            ri = self.gref[i]
            for j in range(i, G):
                v = np.quantile(np.concatenate([ri, self.gref[j]]), q)
                F[i, j] = F[j, i] = v
        self._fmat[q] = F
        return F

    # -- candidate pairs ---------------------------------------------------
    def matched_pairs(self, q, same_method=True):
        """All cross-group pairs with d_ij <= pair-specific floor at level q."""
        F = self.floor_matrix(q)
        out = []
        idx_by_method = collections.defaultdict(list)
        for i in range(self.n):
            idx_by_method[self.method[i] if same_method else "_all_"].append(i)
        for mkey in sorted(idx_by_method):
            idx = np.array(sorted(idx_by_method[mkey]))
            U = self.U[idx]
            g = self.gid[idx]
            m = len(idx)
            ar = np.arange(m)
            BS = 256
            for a0 in range(0, m, BS):
                A = U[a0:a0 + BS]
                ga = g[a0:a0 + BS]
                D = np.sqrt(np.maximum(
                    ((A * A).sum(1)[:, None] + (U * U).sum(1)[None, :] - 2 * A @ U.T), 0.0))
                Fb = F[np.ix_(ga, g)]
                mask = (D <= Fb) & (ga[:, None] != g[None, :]) & \
                       (ar[a0:a0 + BS][:, None] < ar[None, :])
                rr, cc = np.where(mask)
                for r_, c_ in zip(rr, cc):
                    out.append((int(idx[a0 + r_]), int(idx[c_]),
                                float(D[r_, c_]), float(Fb[r_, c_])))
        return out


def rate_and_null(bench, pairs, resolv_attr="resolvable", n_perm=N_PERM, rng=None):
    """Opposite-sign rate among matched pairs whose two cells are both resolvable,
    plus the permutation null holding the matched set fixed."""
    if rng is None:
        rng = np.random.default_rng(SEED)
    res = getattr(bench, resolv_attr)
    B = bench.B
    if not pairs:
        return dict(n_matched=0, n_matched_both_resolvable=0, n_opposite=0,
                    observed_rate=None, null_mean=None, null_ci=None,
                    p_two_sided=None, p_above=None, p_below=None)
    I = np.array([p[0] for p in pairs])
    J = np.array([p[1] for p in pairs])
    both = res[I] & res[J]
    nb = int(both.sum())
    opp = both & (np.sign(B[I]) != np.sign(B[J]))
    nopp = int(opp.sum())
    obs = nopp / nb if nb else None

    # permutation: permute (B, resolvable) jointly within benchmark x method
    null_rates = np.empty(n_perm)
    null_counts = np.empty(n_perm)
    meth = bench.method
    blocks = [np.where(meth == m)[0] for m in sorted(set(meth.tolist()))]
    for t in range(n_perm):
        perm = np.arange(bench.n)
        for blk in blocks:
            perm[blk] = rng.permutation(blk)
        Bp = B[perm]
        rp = res[perm]
        bo = rp[I] & rp[J]
        n_bo = bo.sum()
        n_op = int((bo & (np.sign(Bp[I]) != np.sign(Bp[J]))).sum())
        null_counts[t] = n_op
        null_rates[t] = n_op / n_bo if n_bo else np.nan

    nm = float(np.nanmean(null_rates))
    lo, hi = np.nanpercentile(null_rates, [2.5, 97.5])
    p_above = float((np.nansum(null_rates >= obs) + 1) / (n_perm + 1)) if obs is not None else None
    p_below = float((np.nansum(null_rates <= obs) + 1) / (n_perm + 1)) if obs is not None else None
    return dict(
        n_matched=len(pairs),
        n_matched_both_resolvable=nb,
        n_opposite=nopp,
        observed_rate=obs,
        null_mean=nm,
        null_ci=[float(lo), float(hi)],
        null_count_mean=float(np.mean(null_counts)),
        p_above=p_above,
        p_below=p_below,
        p_two_sided=float(min(1.0, 2 * min(p_above, p_below))) if obs is not None else None,
    )


def random_pair_control(bench, n_draw, rng):
    """Opposite-sign rate for uniformly random cross-group same-method pairs."""
    res = bench.resolvable
    ok = np.where(res)[0]
    if len(ok) < 2:
        return None
    I = rng.choice(ok, n_draw)
    J = rng.choice(ok, n_draw)
    keep = (bench.gid[I] != bench.gid[J]) & (bench.method[I] == bench.method[J])
    I, J = I[keep], J[keep]
    if len(I) == 0:
        return None
    opp = int((np.sign(bench.B[I]) != np.sign(bench.B[J])).sum())
    return {"n": int(len(I)), "opposite_rate": opp / len(I)}


def axis_diff(bench, ci, cj):
    axes = CIFAR_AXES if bench.name == "cifar10c" else INC_AXES
    a = bench.cond[ci].split("|")
    b = bench.cond[cj].split("|")
    return [axes[k] for k in range(len(axes)) if a[k] != b[k]]


def _law_pair_stat(bench, gi, gj, nu=9.0):
    """How separable are the two LAWS behind a matched cell pair, once their replicates
    are averaged?  Distinguishes 'matched only at single-deployment resolution' from
    'matched even at population resolution'."""
    if not hasattr(bench, "_lawcache"):
        bench._lawcache = {}
    key = (int(gi), int(gj))
    if key in bench._lawcache:
        return bench._lawcache[key]
    Sg, Zbar = law_stats(bench, nu)
    S = Sg[gi] / bench.gsize[gi] + Sg[gj] / bench.gsize[gj]
    dl = Zbar[gi] - Zbar[gj]
    d2 = float(dl @ np.linalg.solve(S, dl))
    v = {"hotelling_d2": d2, "p_value": float(stats.chi2.sf(d2, bench.p)),
         "laws_still_indistinguishable_at_alpha0.05": bool(d2 <= stats.chi2.ppf(0.95, bench.p))}
    bench._lawcache[key] = v
    return v


def describe_pair(bench, i, j, d, floor, q):
    gi, gj = bench.gid[i], bench.gid[j]
    return {
        "benchmark": bench.name,
        "method": [str(bench.method[i]), str(bench.method[j])],
        "condition": [str(bench.cond[i]), str(bench.cond[j])],
        "seed": [int(bench.seed[i]), int(bench.seed[j])],
        "differs_on_axes": axis_diff(bench, i, j),
        "Z_distance_noise_sd": float(d),
        "pair_noise_floor_q": q,
        "pair_noise_floor": float(floor),
        "ratio_d_over_floor": float(d / floor) if floor > 0 else None,
        "pair_floor_q05": bench.pair_floor(gi, gj, 0.05),
        "pair_floor_q50": bench.pair_floor(gi, gj, 0.50),
        "frac_same_law_pairs_farther_apart": float(
            (np.concatenate([bench.gref[gi], bench.gref[gj]]) >= d).mean()),
        "B": [float(bench.B[i]), float(bench.B[j])],
        "B_group_mean": [float(bench.gB_mean[gi]), float(bench.gB_mean[gj])],
        "B_group_sd": [float(bench.gB_sd[gi]), float(bench.gB_sd[gj])],
        "B_group_ci95": [
            [float(bench.gB_mean[gi] - stats.t.ppf(0.975, bench.gsize[gi] - 1) * bench.gB_se[gi]),
             float(bench.gB_mean[gi] + stats.t.ppf(0.975, bench.gsize[gi] - 1) * bench.gB_se[gi])],
            [float(bench.gB_mean[gj] - stats.t.ppf(0.975, bench.gsize[gj] - 1) * bench.gB_se[gj]),
             float(bench.gB_mean[gj] + stats.t.ppf(0.975, bench.gsize[gj] - 1) * bench.gB_se[gj])],
        ],
        "B_group_t": [float(bench.gB_t[gi]), float(bench.gB_t[gj])],
        "B_group_p": [float(bench.gB_p[gi]), float(bench.gB_p[gj])],
        "group_n": [int(bench.gsize[gi]), int(bench.gsize[gj])],
        "a0": [float(bench.recs[i]["a0"]), float(bench.recs[j]["a0"])],
        "a_adapted": [float(bench.recs[i]["a_adapted"]), float(bench.recs[j]["a_adapted"])],
        "oracle_action": [str(bench.recs[i]["oracle_action"]), str(bench.recs[j]["oracle_action"])],
        "regime": [str(bench.recs[i]["regime"]), str(bench.recs[j]["regime"])],
        "kga_decision": [str(bench.recs[i].get("kga_decision")), str(bench.recs[j].get("kga_decision"))],
        "zone": [str(bench.recs[i].get("zone")), str(bench.recs[j].get("zone"))],
        "b_hat": [float(bench.recs[i]["b_hat"]) if bench.recs[i].get("b_hat") is not None else None, float(bench.recs[j]["b_hat"]) if bench.recs[j].get("b_hat") is not None else None],
        "Z_raw": [list(map(float, bench.Zraw[i])), list(map(float, bench.Zraw[j]))],
        "Z_names": Z_NAMES,
        "abs_B_gap": float(abs(bench.B[i] - bench.B[j])),
        "law_level": _law_pair_stat(bench, gi, gj),
    }


# ---------------------------------------------------------- group level

def group_level(bench, alpha=0.05, nu=None):
    """Hotelling-style test between LAW means, with pair-specific shrunk covariances.

    Group covariances from 5-10 replicates in 9 dims are singular, so we shrink each
    toward the pooled within-group covariance:
        S_g* = ((n_g-1) S_g + nu S_w) / ((n_g-1) + nu),   nu = p = 9.
    The difference of group means then has covariance S_g*/n_i + S_g*/n_j, and
        d2 = delta' (S_i*/n_i + S_j*/n_j)^{-1} delta   ~approx~  chi2_p .
    Two laws are 'evidence-indistinguishable' iff d2 <= chi2_p(1-alpha).
    """
    p = bench.p
    nu = p if nu is None else nu
    G = len(bench.gkeys)
    Sg = []
    for mem in bench.gmembers:
        C = bench.X[mem] - bench.X[mem].mean(0)
        S = (C.T @ C) / (len(mem) - 1)
        w = (len(mem) - 1)
        Sg.append((w * S + nu * bench.Sw) / (w + nu))
    Zbar = np.array([bench.X[m].mean(0) for m in bench.gmembers])
    thr = stats.chi2.ppf(1 - alpha, p)
    meth = np.array([k[0] for k in bench.gkeys])
    sig = bench.gB_p < ALPHA_B
    out = []
    for i in range(G):
        for j in range(i + 1, G):
            if meth[i] != meth[j]:
                continue
            Sij = Sg[i] / bench.gsize[i] + Sg[j] / bench.gsize[j]
            delta = Zbar[i] - Zbar[j]
            d2 = float(delta @ np.linalg.solve(Sij, delta))
            if d2 <= thr:
                out.append((i, j, d2))
    pairs = out
    res = []
    for i, j, d2 in pairs:
        both = sig[i] and sig[j] and abs(bench.gB_mean[i]) >= MIN_ABS_B and abs(bench.gB_mean[j]) >= MIN_ABS_B
        res.append(both and (np.sign(bench.gB_mean[i]) != np.sign(bench.gB_mean[j])))
    n_res = sum(1 for i, j, _ in pairs
                if sig[i] and sig[j] and abs(bench.gB_mean[i]) >= MIN_ABS_B and abs(bench.gB_mean[j]) >= MIN_ABS_B)
    return pairs, res, n_res, float(thr)




# ------------------------------------------------- law-level detail & nulls

def _lam_upper(d2, df, conf=0.95):
    """Upper (1-conf) confidence bound on the noncentrality lambda given observed d2.
    Solve for lambda such that P(chi2_df(lambda) <= d2) = 1 - conf.  This turns
    'failed to reject equality' into a quantitative equivalence statement: the true
    squared evidence separation (in units of the SE of the mean difference) is at
    most lam_upper with confidence `conf`."""
    lo, hi = 0.0, 1.0
    while stats.ncx2.cdf(d2, df, hi) > 1 - conf and hi < 1e6:
        hi *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if stats.ncx2.cdf(d2, df, mid) > 1 - conf:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def law_stats(bench, nu=None):
    p = bench.p
    nu = p if nu is None else nu
    Sg = []
    for mem in bench.gmembers:
        C = bench.X[mem] - bench.X[mem].mean(0)
        S = (C.T @ C) / (len(mem) - 1)
        w = len(mem) - 1
        Sg.append((w * S + nu * bench.Sw) / (w + nu))
    Zbar = np.array([bench.X[m].mean(0) for m in bench.gmembers])
    return Sg, Zbar


def law_level_full(bench, alphas=(0.05, 0.20), nus=(4.5, 9.0, 18.0), n_perm=N_PERM, rng=None):
    """Law-level (population-level) instantiation of lem:nonid, with sensitivity and a
    permutation null over the law -> mean-benefit assignment."""
    if rng is None:
        rng = np.random.default_rng(SEED + 3571)
    p = bench.p
    G = len(bench.gkeys)
    meth = np.array([k[0] for k in bench.gkeys])
    sig = (bench.gB_p < ALPHA_B) & (np.abs(bench.gB_mean) >= MIN_ABS_B)
    out = {"sensitivity": {}, "detail": [], "permutation_null": {}}

    base_pairs = None
    for nu in nus:
        Sg, Zbar = law_stats(bench, nu)
        for alpha in alphas:
            thr = stats.chi2.ppf(1 - alpha, p)
            pairs = []
            for i in range(G):
                for j in range(i + 1, G):
                    if meth[i] != meth[j]:
                        continue
                    Sij = Sg[i] / bench.gsize[i] + Sg[j] / bench.gsize[j]
                    delta = Zbar[i] - Zbar[j]
                    d2 = float(delta @ np.linalg.solve(Sij, delta))
                    if d2 <= thr:
                        pairs.append((i, j, d2))
            nres = sum(1 for i, j, _ in pairs if sig[i] and sig[j])
            nopp = sum(1 for i, j, _ in pairs
                       if sig[i] and sig[j] and np.sign(bench.gB_mean[i]) != np.sign(bench.gB_mean[j]))
            out["sensitivity"][f"nu={nu},alpha={alpha}"] = {
                "n_indistinguishable": len(pairs),
                "n_both_resolvable": nres,
                "n_opposite": nopp,
                "rate": (nopp / nres) if nres else None,
            }
            if nu == 9.0 and alpha == 0.05:
                base_pairs = pairs

    # detail on the opposite-sign law pairs at the canonical setting
    Sg, Zbar = law_stats(bench, 9.0)
    opp = [(i, j, d2) for i, j, d2 in base_pairs
           if sig[i] and sig[j] and np.sign(bench.gB_mean[i]) != np.sign(bench.gB_mean[j])]
    opp.sort(key=lambda x: x[2])
    for i, j, d2 in opp:
        se_i = np.sqrt(np.diag(Sg[i]) / bench.gsize[i])
        se_j = np.sqrt(np.diag(Sg[j]) / bench.gsize[j])
        zi, zj = Zbar[i], Zbar[j]
        tcoord = (zi - zj) / np.sqrt(se_i ** 2 + se_j ** 2)
        out["detail"].append({
            "laws": [list(bench.gkeys[i]), list(bench.gkeys[j])],
            "n_replicates": [int(bench.gsize[i]), int(bench.gsize[j])],
            "hotelling_d2": float(d2),
            "chi2_df": p,
            "hotelling_p_value": float(stats.chi2.sf(d2, p)),
            "equivalence_lambda_upper95": _lam_upper(d2, p),
            "per_coordinate": [
                {"name": KEEP[k],
                 "law1_mean_transformed": float(zi[k]), "law1_se": float(se_i[k]),
                 "law2_mean_transformed": float(zj[k]), "law2_se": float(se_j[k]),
                 "z_stat": float(tcoord[k])}
                for k in range(p)],
            "max_abs_per_coordinate_z": float(np.abs(tcoord).max()),
            "B_mean": [float(bench.gB_mean[i]), float(bench.gB_mean[j])],
            "B_sd": [float(bench.gB_sd[i]), float(bench.gB_sd[j])],
            "B_ci95": [
                [float(bench.gB_mean[i] - stats.t.ppf(0.975, bench.gsize[i] - 1) * bench.gB_se[i]),
                 float(bench.gB_mean[i] + stats.t.ppf(0.975, bench.gsize[i] - 1) * bench.gB_se[i])],
                [float(bench.gB_mean[j] - stats.t.ppf(0.975, bench.gsize[j] - 1) * bench.gB_se[j]),
                 float(bench.gB_mean[j] + stats.t.ppf(0.975, bench.gsize[j] - 1) * bench.gB_se[j])]],
            "B_p": [float(bench.gB_p[i]), float(bench.gB_p[j])],
            "B_replicates": [[float(x) for x in bench.B[bench.gmembers[i]]],
                             [float(x) for x in bench.B[bench.gmembers[j]]]],
            "a0_mean": [float(np.mean([bench.recs[k]["a0"] for k in bench.gmembers[i]])),
                        float(np.mean([bench.recs[k]["a0"] for k in bench.gmembers[j]]))],
            "a_adapted_mean": [float(np.mean([bench.recs[k]["a_adapted"] for k in bench.gmembers[i]])),
                               float(np.mean([bench.recs[k]["a_adapted"] for k in bench.gmembers[j]]))],
            "welch_t_on_B": float(stats.ttest_ind(bench.B[bench.gmembers[i]],
                                                  bench.B[bench.gmembers[j]],
                                                  equal_var=False).statistic),
            "welch_p_on_B": float(stats.ttest_ind(bench.B[bench.gmembers[i]],
                                                  bench.B[bench.gmembers[j]],
                                                  equal_var=False).pvalue),
        })

    # permutation null at law level: permute (Bmean, sd, p) across laws within method
    I = np.array([x[0] for x in base_pairs]); J = np.array([x[1] for x in base_pairs])
    counts = np.empty(n_perm); rates = np.empty(n_perm)
    blocks = [np.where(meth == m)[0] for m in sorted(set(meth.tolist()))]
    sgn = np.sign(bench.gB_mean)
    for t in range(n_perm):
        perm = np.arange(G)
        for blk in blocks:
            perm[blk] = rng.permutation(blk)
        sp, gp = sig[perm], sgn[perm]
        bo = sp[I] & sp[J]
        nb = bo.sum()
        no = int((bo & (gp[I] != gp[J])).sum())
        counts[t] = no
        rates[t] = no / nb if nb else np.nan
    n_obs = sum(1 for i, j, _ in base_pairs
                if sig[i] and sig[j] and np.sign(bench.gB_mean[i]) != np.sign(bench.gB_mean[j]))
    n_res_obs = sum(1 for i, j, _ in base_pairs if sig[i] and sig[j])
    obs_rate = n_obs / n_res_obs if n_res_obs else None
    out["permutation_null"] = {
        "null_rate_mean": float(np.nanmean(rates)),
        "null_rate_ci95": [float(x) for x in np.nanpercentile(rates, [2.5, 97.5])],
        "null_count_mean": float(counts.mean()),
        "null_count_ci95": [float(x) for x in np.percentile(counts, [2.5, 97.5])],
        "observed_rate": obs_rate,
        "observed_count": n_obs,
        "p_below": float((np.nansum(rates <= obs_rate) + 1) / (n_perm + 1)) if obs_rate is not None else None,
        "p_above": float((np.nansum(rates >= obs_rate) + 1) / (n_perm + 1)) if obs_rate is not None else None,
    }
    return out


def cell_pair_equivalence(bench, i, j, d):
    """Equivalence bound for a single matched CELL pair, expressed in units of the
    per-cell noise sd (the pooled within-group whitening).  Under the whitened metric a
    same-law pair has d^2 ~ chi2_9 with noncentrality 0 up to heteroscedasticity, so the
    upper confidence bound on the true separation is lam_upper(d^2, 2*... )."""
    # difference of two independent cells has noise covariance 2*I in whitened units
    d2_scaled = d * d / 2.0
    lam = _lam_upper(d2_scaled, bench.p)
    lam = 0.0 if lam < 1e-9 else lam
    central_p = float(stats.chi2.cdf(d2_scaled, bench.p))
    return {"d": float(d), "d2_over_2": float(d2_scaled),
            "equivalence_lambda_upper95_in_noise_sd2": lam,
            "implied_max_true_separation_noise_sd": float(np.sqrt(2 * lam)),
            "central_chi2_cdf": central_p,
            "closer_than_pooled_same_law_noise": bool(central_p < 0.05),
            "note": ("bound degenerate at 0: the observed separation is smaller than the "
                     "POOLED same-law noise would typically produce, i.e. the pooled "
                     "whitening overstates the noise for these two cells; the "
                     "pair-specific floor and frac_same_law_pairs_farther_apart are the "
                     "operative evidence for this pair")
            if central_p < 0.05 else ""}




def exact_pair_tests(bench, i, j, nu=9.0, n_max=20000, rng=None):
    """Assumption-free exchangeability tests for one LAW pair.

    (a) Z: pool the two laws' replicate evidence vectors and re-split them into groups of
        the original sizes; recompute the shrunk-covariance d^2 for each split.  The
        observed d^2's position in that reference distribution is an exact (or Monte-Carlo
        exact) p-value for 'the two laws have exchangeable evidence'.  A LARGE p means the
        evidence cannot be told apart at all -- which is what we want to certify.
    (b) B: exact Mann-Whitney U on the replicate benefits, and the rank separation.
    """
    if rng is None:
        rng = np.random.default_rng(SEED + 777)
    mi, mj = bench.gmembers[i], bench.gmembers[j]
    ni, nj = len(mi), len(mj)
    Xp = np.vstack([bench.X[mi], bench.X[mj]])
    N = ni + nj

    def d2_of(idxA, idxB):
        A, Bm = Xp[idxA], Xp[idxB]
        Ca = A - A.mean(0); Cb = Bm - Bm.mean(0)
        Sa = (Ca.T @ Ca) / (len(idxA) - 1); Sb = (Cb.T @ Cb) / (len(idxB) - 1)
        Sa = ((len(idxA) - 1) * Sa + nu * bench.Sw) / ((len(idxA) - 1) + nu)
        Sb = ((len(idxB) - 1) * Sb + nu * bench.Sw) / ((len(idxB) - 1) + nu)
        S = Sa / len(idxA) + Sb / len(idxB)
        dl = A.mean(0) - Bm.mean(0)
        return float(dl @ np.linalg.solve(S, dl))

    obs = d2_of(np.arange(ni), np.arange(ni, N))
    from math import comb
    total = comb(N, ni)
    vals = []
    if total <= n_max:
        for combo in itertools.combinations(range(N), ni):
            a = np.array(combo); b = np.array([k for k in range(N) if k not in set(combo)])
            vals.append(d2_of(a, b))
        exact = True
    else:
        for _ in range(n_max):
            pm = rng.permutation(N)
            vals.append(d2_of(pm[:ni], pm[ni:]))
        exact = False
    vals = np.array(vals)
    p_sep = float((vals >= obs).mean())      # large => cannot separate the evidence

    u = stats.mannwhitneyu(bench.B[mi], bench.B[mj], alternative="two-sided", method="exact")
    return {
        "Z_exchangeability_reference": "exact" if exact else f"MC({n_max})",
        "Z_observed_d2": obs,
        "Z_frac_resplits_with_larger_d2": p_sep,
        "Z_resplit_d2_median": float(np.median(vals)),
        "B_mannwhitney_U": float(u.statistic),
        "B_mannwhitney_p_exact": float(u.pvalue),
        "B_ranges": [[float(bench.B[mi].min()), float(bench.B[mi].max())],
                     [float(bench.B[mj].min()), float(bench.B[mj].max())]],
        "B_perfect_rank_separation": bool(bench.B[mi].max() < bench.B[mj].min()
                                          or bench.B[mj].max() < bench.B[mi].min()),
    }


# ------------------------------------------------------------------ main

def main():
    results = {"seed": SEED, "n_permutations": N_PERM, "min_abs_B": MIN_ABS_B,
               "alpha_B": ALPHA_B, "match_quantiles": MATCH_QUANTILES,
               "Z_kept_coordinates": KEEP, "benchmarks": {}}

    cifar_recs, cifar_files = load(CIFAR_GLOB, "cifar10c")
    inc_recs, inc_files = load(INC_GLOB, "imagenetc")
    def _rel(p):  # record repository-relative paths, not machine paths
        p = os.path.normpath(p)
        return p[p.index(os.path.join("experiments", "kbound")):]
    results["input_files"] = {"cifar10c": [_rel(p) for p in cifar_files],
                              "imagenetc": [_rel(p) for p in inc_files]}

    benches = [Bench("cifar10c", cifar_recs), Bench("imagenetc", inc_recs)]

    for bench in benches:
        rng = np.random.default_rng(SEED + {"cifar10c": 11, "imagenetc": 23}[bench.name])
        blk = {}
        blk["n_cells"] = bench.n
        blk["n_groups_laws"] = len(bench.gkeys)
        blk["group_sizes"] = sorted(collections.Counter(bench.gsize.tolist()).items())
        blk["methods"] = sorted(set(bench.method.tolist()))
        blk["Z_exact_redundancy_max_residual"] = {
            "entropy_drop_minus(pre-post)": bench.redundancy[0],
            "pbal_drop_minus(pre-post)": bench.redundancy[1]}
        blk["pooled_within_group_cov_dof"] = bench.Sw_dof
        blk["pooled_within_group_cov_condition_number"] = bench.Sw_cond
        blk["noise_floor_global"] = bench.global_floor()
        blk["n_cells_resolvable_strict"] = int(bench.resolvable.sum())
        blk["n_cells_resolvable_loose"] = int(bench.resolvable_loose.sum())
        blk["frac_B_positive"] = float((bench.B > 0).mean())
        blk["frac_B_positive_among_resolvable"] = float(
            (bench.B[bench.resolvable] > 0).mean()) if bench.resolvable.any() else None
        blk["random_pair_control"] = random_pair_control(bench, 200000, rng)

        blk["by_quantile"] = {}
        best_pairs_all = []
        for q in MATCH_QUANTILES:
            pairs = bench.matched_pairs(q, same_method=True)
            r = rate_and_null(bench, pairs, "resolvable", rng=np.random.default_rng(SEED + int(q * 1000)))
            r_loose = rate_and_null(bench, pairs, "resolvable_loose",
                                    rng=np.random.default_rng(SEED + 7 + int(q * 1000)))
            # opposite-sign matched pairs, ranked by (distance / floor) then |B gap|
            I = np.array([p[0] for p in pairs]) if pairs else np.array([], int)
            J = np.array([p[1] for p in pairs]) if pairs else np.array([], int)
            opp_idx = []
            if pairs:
                both = bench.resolvable[I] & bench.resolvable[J]
                oppm = both & (np.sign(bench.B[I]) != np.sign(bench.B[J]))
                opp_idx = np.where(oppm)[0]
            recs_out = []
            for k in opp_idx:
                i, j, d, fl = pairs[k]
                recs_out.append((d / fl, -abs(bench.B[i] - bench.B[j]), i, j, d, fl))
            recs_out.sort()
            blk["by_quantile"][str(q)] = {
                "n_matched_pairs": len(pairs),
                "strict": r,
                "loose": r_loose,
                "n_opposite_sign_strict": len(opp_idx),
                "axis_breakdown_of_opposite_pairs": dict(collections.Counter(
                    "+".join(axis_diff(bench, i, j)) or "identical"
                    for _, _, i, j, _, _ in recs_out)),
                "top_pairs": [describe_pair(bench, i, j, d, fl, q)
                              for _, _, i, j, d, fl in recs_out[:10]],
            }
            if q == HEADLINE_Q:
                best_pairs_all = recs_out

        # cross-method (secondary)
        pairs_cm = bench.matched_pairs(HEADLINE_Q, same_method=False)
        blk["cross_method_headline_q"] = rate_and_null(
            bench, pairs_cm, "resolvable", rng=np.random.default_rng(SEED + 99))

        # group-level (law-level) analysis
        gp, gres, g_nres, thr = group_level(bench)
        gopp = [(i, j, d2) for (i, j, d2), r in zip(gp, gres) if r]
        blk["group_level"] = {
            "chi2_threshold_alpha0.05_df9": thr,
            "n_law_pairs_tested": int(len(bench.gkeys) * (len(bench.gkeys) - 1) / 2),
            "n_law_pairs_indistinguishable": len(gp),
            "n_indistinguishable_both_signs_resolvable": g_nres,
            "n_indistinguishable_opposite_sign": len(gopp),
            "opposite_rate": (len(gopp) / g_nres) if g_nres else None,
            "examples": [
                {
                    "laws": [list(bench.gkeys[i]), list(bench.gkeys[j])],
                    "hotelling_d2": float(d2),
                    "B_mean": [float(bench.gB_mean[i]), float(bench.gB_mean[j])],
                    "B_ci95": [
                        [float(bench.gB_mean[i] - stats.t.ppf(0.975, bench.gsize[i] - 1) * bench.gB_se[i]),
                         float(bench.gB_mean[i] + stats.t.ppf(0.975, bench.gsize[i] - 1) * bench.gB_se[i])],
                        [float(bench.gB_mean[j] - stats.t.ppf(0.975, bench.gsize[j] - 1) * bench.gB_se[j]),
                         float(bench.gB_mean[j] + stats.t.ppf(0.975, bench.gsize[j] - 1) * bench.gB_se[j])]],
                    "B_p": [float(bench.gB_p[i]), float(bench.gB_p[j])],
                }
                for i, j, d2 in sorted(gopp, key=lambda x: x[2])[:10]],
        }

        blk["law_level_full"] = law_level_full(bench)
        for dd in blk["law_level_full"]["detail"]:
            gi = bench.gkeys.index(tuple(dd["laws"][0]))
            gj = bench.gkeys.index(tuple(dd["laws"][1]))
            dd["exact_tests"] = exact_pair_tests(bench, gi, gj)
        for q in MATCH_QUANTILES:
            for tp in blk["by_quantile"][str(q)]["top_pairs"]:
                tp["equivalence"] = cell_pair_equivalence(bench, None, None, tp["Z_distance_noise_sd"])
        results["benchmarks"][bench.name] = blk
        print(f"[{bench.name}] cells={bench.n} laws={len(bench.gkeys)} "
              f"floor(q50)={blk['noise_floor_global']['q50']:.3f} "
              f"floor(q95)={blk['noise_floor_global']['q95']:.3f}", flush=True)
        for q in MATCH_QUANTILES:
            s = blk["by_quantile"][str(q)]
            print(f"   q={q}: matched={s['n_matched_pairs']} "
                  f"both_resolvable={s['strict']['n_matched_both_resolvable']} "
                  f"opposite={s['strict']['n_opposite']} "
                  f"rate={s['strict']['observed_rate']} "
                  f"null={s['strict']['null_mean']}", flush=True)
        print(f"   group-level: indist={blk['group_level']['n_law_pairs_indistinguishable']} "
              f"opposite={blk['group_level']['n_indistinguishable_opposite_sign']}", flush=True)

    with open(os.path.join(OUT_DIR, "necessity_nn_results.json"), "w") as f:
        json.dump(results, f, indent=1)
    print("wrote necessity_nn_results.json")
    return results


if __name__ == "__main__":
    main()
