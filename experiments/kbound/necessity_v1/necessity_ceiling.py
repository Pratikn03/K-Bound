#!/usr/bin/env python3
"""
NECESSITY BY PREDICTIVE-CEILING ARGUMENT
========================================

Target: demonstrate matched-evidence non-identifiability (lem:nonid / lem:fibre) on the
real K-Bound artifacts, WITHOUT hunting individual pairs -- by characterising the
irreducible ambiguity of the label-free evidence channel Z as a *population* property.

  (P1) PREDICTIVE CEILING.  Best cross-fitted label-free predictor of sign(Delta) from Z.
       Its accuracy upper-bounds what ANY frontier rule can achieve from this evidence.
       Protocols: leave-one-corruption-out, leave-one-seed-out, grouped K-fold
       (replicate-safe).  Ceiling = max over model class within each protocol.

  (P2) MODEL-BASED AMBIGUITY.  From the calibrated out-of-fold p_hat(Z) = Pr(sign=+1|Z):
       conditional sign variance E[p(1-p)] and the mass with p_hat away from 0 and 1.

  (P3) NEIGHBOURHOOD AMBIGUITY (model-free).  Empirical noise floor r* = median distance
       between standardized-Z vectors of *replicates of the same nominal deployment cell*
       (independent draws of the same deployment condition -> pure evidence noise).
       For each cell i: N_i = records within r* belonging to a DIFFERENT nominal cell.
       p_i = Pr(sign Delta = +1 | Z in N_i).  Because neighbours cluster by nominal cell,
       the interval on p_i is a CLUSTER BOOTSTRAP over distinct nominal cells (resampling
       cells, not records) -- this is the guard against pseudo-replication.  A cell is
       CERTIFIED-AMBIGUOUS when the whole cluster-robust interval lies inside
       [amb_lo, amb_hi]: neither sign is near-determined on the matched-evidence fibre.
       CERTIFIED-DETERMINED when the interval lies entirely outside.

  (P4) BAND WIDTH IN M.  Local fibre radius Gamma_hat(z) = quantile_{1-alpha}|B - med_N B|
       and its residualised version on gamma = B - M_cv(Z); within/between-fibre variance
       decomposition; comparison against the episode-conformal beta_hat.

  (P5) NULL CONTROL.  Identical pipeline and identical neighbourhood geometry with the
       labels (B) permuted across cells.

LABEL DISCIPLINE:  B, a_oracle, oracle_action, regime are labels.  They are used ONLY as
evaluation targets / as the thing whose conditional law is being estimated.  They never
enter the distance metric, the neighbourhood construction, or any feature.

Outputs: necessity_ceiling_results.json
"""

import json
import glob
import os
import collections
import itertools
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import beta as beta_dist
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor,
                              RandomForestClassifier)
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, brier_score_loss
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # experiments/kbound
SEED = 20260727
ALPHA = 0.10                  # (1-alpha) fibre-radius quantile, matches the paper
MIN_NBRS = 8                  # min other-cell neighbour records
MIN_CLUSTERS = 5              # min DISTINCT nominal cells in a neighbourhood
AMB_LO, AMB_HI = 0.05, 0.95   # certified-ambiguity band (primary)
N_BOOT = 300                  # cluster-bootstrap resamples
N_PERM_NBR = 20               # permutations for the neighbourhood null
N_PERM_CEIL = 5               # permutations for the predictive-ceiling null

rng = np.random.default_rng(SEED)


# ----------------------------------------------------------------------------- loading
def load(benchmark):
    if benchmark == "cifar10c":
        pat = f"{ROOT}/results/stress_grid_multiseed_v1/seed*/per_condition_cifar10c_*.json"
    elif benchmark == "imagenetc":
        pat = f"{ROOT}/results/win_hunt_v5_imagenetc_ms/pooled_5seed/per_condition_imagenetc_*.json"
    else:
        raise ValueError(benchmark)
    files = sorted(glob.glob(pat))
    recs = []
    for f in files:
        d = json.load(open(f))
        for r in d["records"]:
            r.setdefault("method", d.get("method"))
            r.setdefault("seed", d.get("seed"))
            recs.append(r)
    assert recs, f"no records for {benchmark}"
    names = recs[0]["Z_names"]
    for r in recs:
        assert r["Z_names"] == names
    return recs, names, files


def parse(recs, benchmark):
    Z = np.asarray([r["Z"] for r in recs], dtype=float)
    B = np.asarray([r["B"] for r in recs], dtype=float)
    method = np.asarray([r["method"] for r in recs])
    seed = np.asarray([int(r["seed"]) for r in recs])
    parts = [r["condition"].split("|") for r in recs]
    corruption = np.asarray([p[0] for p in parts])
    # nominal deployment cell = deployment condition without the replicate index, x method
    # base condition   = deployment condition without the replicate index (method-free)
    if benchmark == "cifar10c":
        base = np.asarray(["|".join(p[:5]) for p in parts])
    else:
        base = np.asarray(["|".join(p) for p in parts])
    nominal = np.asarray([b + "|" + m for b, m in zip(base, method)])
    cond = np.asarray([r["condition"] for r in recs])
    return dict(Z=Z, B=B, method=method, seed=seed, corruption=corruption,
                base=base, nominal=nominal, condition=cond)


# ---------------------------------------------------------------------------- geometry
def standardize(Z):
    mu, sd = Z.mean(0), Z.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (Z - mu) / sd


def noise_floor(Zs, nominal):
    idx = collections.defaultdict(list)
    for i, k in enumerate(nominal):
        idx[k].append(i)
    d = [np.linalg.norm(Zs[a] - Zs[b])
         for ii in idx.values() for a, b in itertools.combinations(ii, 2)]
    d = np.asarray(d)
    n = len(Zs)
    bg = []
    for _ in range(min(200000, 40 * n)):
        a, b = rng.integers(0, n, 2)
        if nominal[a] != nominal[b]:
            bg.append(np.linalg.norm(Zs[a] - Zs[b]))
    bg = np.asarray(bg)
    r_star = float(np.median(d))
    return dict(
        n_replicate_pairs=int(len(d)),
        replicate_q=dict(zip(["p10", "p25", "p50", "p75", "p90"],
                             [float(x) for x in np.percentile(d, [10, 25, 50, 75, 90])])),
        background_q=dict(zip(["p1", "p5", "p10", "p25", "p50"],
                              [float(x) for x in np.percentile(bg, [1, 5, 10, 25, 50])])),
        r_star=r_star,
        frac_background_below_r_star=float((bg <= r_star).mean()),
        replicate_dist_all=None,
    ), d


# ------------------------------------------------------------------- predictive ceiling
def _models():
    return {
        "logreg": lambda: LogisticRegression(max_iter=5000, C=1.0),
        "gbm": lambda: HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=0),
        "rf": lambda: RandomForestClassifier(
            n_estimators=500, min_samples_leaf=5, n_jobs=-1, random_state=0),
    }


def _folds(protocol, d, n):
    if protocol == "loco":
        for c in sorted(set(d["corruption"])):
            te = d["corruption"] == c
            yield f"corruption={c}", ~te, te
    elif protocol == "loso":
        for s in sorted(set(d["seed"])):
            te = d["seed"] == s
            yield f"seed={s}", ~te, te
    elif protocol == "grouped":
        gkf = GroupKFold(n_splits=5)
        for k, (tr, te) in enumerate(gkf.split(np.zeros(n), groups=d["nominal"])):
            m_tr = np.zeros(n, bool); m_tr[tr] = True
            m_te = np.zeros(n, bool); m_te[te] = True
            yield f"fold{k}", m_tr, m_te
    else:
        raise ValueError(protocol)


def ceiling(d, y, protocols=("loco", "loso", "grouped"), quiet=False):
    Zs = standardize(d["Z"])
    n = len(y)
    out, oof_store = {}, {}
    for proto in protocols:
        for mname, mk in _models().items():
            oof = np.full(n, np.nan)
            for fold, tr, te in _folds(proto, d, n):
                ytr = y[tr]
                if len(set(ytr)) < 2:
                    oof[te] = ytr.mean()
                    continue
                m = mk()
                m.fit(Zs[tr], ytr)
                oof[te] = m.predict_proba(Zs[te])[:, 1]
            ok = ~np.isnan(oof)
            yy, pp = y[ok], oof[ok]
            if len(set(yy)) < 2:
                continue
            out[f"{proto}|{mname}"] = dict(
                protocol=proto, model=mname, n=int(ok.sum()),
                auc=float(roc_auc_score(yy, pp)),
                acc=float(((pp > 0.5).astype(int) == yy).mean()),
                balanced_acc=float(balanced_accuracy_score(yy, (pp > 0.5).astype(int))),
                brier=float(brier_score_loss(yy, pp)),
                majority_baseline_acc=float(max(yy.mean(), 1 - yy.mean())),
                mean_cond_sign_var=float(np.mean(pp * (1 - pp))),
                frac_p_in_25_75=float(np.mean((pp >= 0.25) & (pp <= 0.75))),
                frac_p_in_05_95=float(np.mean((pp >= 0.05) & (pp <= 0.95))),
            )
            oof_store[f"{proto}|{mname}"] = oof
            if not quiet:
                o = out[f"{proto}|{mname}"]
                print(f"    {proto:8s} {mname:7s} AUC={o['auc']:.3f} acc={o['acc']:.3f} "
                      f"(base {o['majority_baseline_acc']:.3f}) bal={o['balanced_acc']:.3f} "
                      f"Ep(1-p)={o['mean_cond_sign_var']:.3f}")
    return out, oof_store


def reliability(y, p, nbins=10):
    ok = ~np.isnan(p)
    y, p = y[ok], p[ok]
    edges = np.quantile(p, np.linspace(0, 1, nbins + 1))
    edges[0] -= 1e-9; edges[-1] += 1e-9
    rows, tot = [], 0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p > a) & (p <= b)
        if m.sum() < 5:
            continue
        rows.append(dict(n=int(m.sum()), p_mean=float(p[m].mean()), y_mean=float(y[m].mean())))
        tot += int(m.sum())
    ece = float(sum(r["n"] * abs(r["p_mean"] - r["y_mean"]) for r in rows) / max(1, tot))
    return dict(bins=rows, ece=ece)


# ------------------------------------------------------- neighbourhood, cluster-robust
class NbrStruct:
    """Precomputed neighbourhood geometry, grouped by nominal cell (the cluster unit)."""

    def __init__(self, Zs, exclude_key, r):
        t = cKDTree(Zs)
        raw = t.query_ball_point(Zs, r)
        n = len(Zs)
        self.n = n
        self.r = float(r)
        self.idx = []        # neighbour record indices, sorted by cluster
        self.off = []        # reduceat offsets into idx marking cluster boundaries
        self.ncl = np.zeros(n, int)
        self.nnb = np.zeros(n, int)
        for i in range(n):
            l = [j for j in raw[i] if exclude_key[j] != exclude_key[i]]
            if not l:
                self.idx.append(np.zeros(0, int)); self.off.append(np.zeros(0, int))
                continue
            keys = exclude_key[l]
            order = np.argsort(keys, kind="stable")
            l = np.asarray(l)[order]
            ks = keys[order]
            bnd = np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1]
            self.idx.append(l); self.off.append(bnd)
            self.ncl[i] = len(bnd)
            self.nnb[i] = len(l)
        self.eligible = (self.nnb >= MIN_NBRS) & (self.ncl >= MIN_CLUSTERS)


def _cp(k, m, conf=0.95):
    a = (1 - conf) / 2
    lo = 0.0 if k <= 0 else float(beta_dist.ppf(a, k, m - k + 1))
    hi = 1.0 if k >= m else float(beta_dist.ppf(1 - a, k + 1, m - k))
    return lo, hi


def cluster_boot_ci(k_g, n_g, nboot, gen):
    """Interval for p = sum k / sum n, robust to clustering by nominal deployment cell.

    Primary: percentile bootstrap resampling CLUSTERS (not records).  The bootstrap is
    degenerate (zero width) when every cluster has the same rate -- e.g. all-positive
    neighbourhoods -- so we widen it to at least the Clopper-Pearson interval computed
    with the number of DISTINCT CELLS as the effective sample size.  Both directions are
    widened, so neither ambiguity nor determinacy can be certified by a degenerate
    interval."""
    G = len(k_g)
    ii = gen.integers(0, G, (nboot, G))
    ps = k_g[ii].sum(1) / n_g[ii].sum(1)
    blo, bhi = float(np.percentile(ps, 2.5)), float(np.percentile(ps, 97.5))
    p = k_g.sum() / n_g.sum()
    clo, chi = _cp(int(round(p * G)), G)
    return min(blo, clo), max(bhi, chi)


def nbr_ambiguity(ns: NbrStruct, B, gamma=None, alpha=ALPHA,
                  amb_lo=AMB_LO, amb_hi=AMB_HI, nboot=N_BOOT, gen=None):
    gen = gen or np.random.default_rng(0)
    sgn = (B > 0).astype(float)
    n = ns.n
    ev = ns.eligible
    p_hat = np.full(n, np.nan)
    ci_lo = np.full(n, np.nan); ci_hi = np.full(n, np.nan)
    amb_cert = np.zeros(n, bool); amb_point = np.zeros(n, bool)
    amb_strict = np.zeros(n, bool); det_cert = np.zeros(n, bool)
    amb_cert_strong = np.zeros(n, bool); det_cert_relaxed = np.zeros(n, bool)
    band_B = np.full(n, np.nan); band_gamma = np.full(n, np.nan)
    regret = np.full(n, np.nan)
    var_within = np.full(n, np.nan); mean_gamma = np.full(n, np.nan)
    for i in np.flatnonzero(ev):
        l = ns.idx[i]; off = ns.off[i]
        s = sgn[l]
        k_g = np.add.reduceat(s, off)
        n_g = np.diff(np.r_[off, len(l)]).astype(float)
        p = k_g.sum() / n_g.sum()
        p_hat[i] = p
        lo, hi = cluster_boot_ci(k_g, n_g, nboot, gen)
        ci_lo[i], ci_hi[i] = lo, hi
        amb_cert[i] = (lo >= amb_lo) and (hi <= amb_hi)
        amb_point[i] = (amb_lo <= p <= amb_hi)
        amb_strict[i] = (0.25 <= p <= 0.75)
        det_cert[i] = (hi < amb_lo) or (lo > amb_hi)
        # second, certifiable-at-this-G pair of certificates on the [0.25, 0.75] band
        amb_cert_strong[i] = (lo >= 0.25) and (hi <= 0.75)
        det_cert_relaxed[i] = (hi < 0.25) or (lo > 0.75)
        bn = B[l]
        band_B[i] = float(np.quantile(np.abs(bn - np.median(bn)), 1 - alpha))
        if gamma is not None:
            gn = gamma[l]
            band_gamma[i] = float(np.quantile(np.abs(gn - np.median(gn)), 1 - alpha))
            var_within[i] = float(np.var(gn)); mean_gamma[i] = float(np.mean(gn))
        regret[i] = float(min(np.mean(np.maximum(bn, 0.0)), np.mean(np.maximum(-bn, 0.0))))
    return dict(evaluated=ev, p_hat=p_hat, ci_lo=ci_lo, ci_hi=ci_hi,
                amb_cert=amb_cert, amb_point=amb_point, amb_strict=amb_strict,
                det_cert=det_cert, amb_cert_strong=amb_cert_strong,
                det_cert_relaxed=det_cert_relaxed, band_B=band_B, band_gamma=band_gamma,
                regret=regret, nb_count=ns.nnb, ncl=ns.ncl,
                var_within=var_within, mean_gamma=mean_gamma)


def summarise_nbr(res, B, gamma=None, tag=""):
    ev = res["evaluated"]
    n_ev = int(ev.sum())
    if n_ev == 0:
        return dict(tag=tag, n_cells=int(len(B)), n_evaluated=0, frac_evaluated=0.0,
                    frac_ambiguous_certified=float("nan"), frac_ambiguous_point=float("nan"),
                    frac_ambiguous_strict_25_75=float("nan"),
                    frac_determined_certified=float("nan"),
                    band_B_median=float("nan"), regret_mean=float("nan"))
    out = dict(
        tag=tag, n_cells=int(len(B)), n_evaluated=n_ev, frac_evaluated=float(ev.mean()),
        median_neighbours=float(np.median(res["nb_count"][ev])),
        median_distinct_cells=float(np.median(res["ncl"][ev])),
        frac_ambiguous_certified=float(res["amb_cert"][ev].mean()),
        frac_ambiguous_point=float(res["amb_point"][ev].mean()),
        frac_ambiguous_strict_25_75=float(res["amb_strict"][ev].mean()),
        frac_determined_certified=float(res["det_cert"][ev].mean()),
        frac_ambiguous_certified_strong_25_75=float(res["amb_cert_strong"][ev].mean()),
        frac_determined_certified_relaxed_25_75=float(res["det_cert_relaxed"][ev].mean()),
        frac_undecided=float(1 - res["amb_cert"][ev].mean() - res["det_cert"][ev].mean()),
        p_hat_quantiles=dict(zip(["p05", "p25", "p50", "p75", "p95"],
                                 [float(x) for x in np.nanpercentile(res["p_hat"][ev], [5, 25, 50, 75, 95])])),
        band_B_median=float(np.nanmedian(res["band_B"][ev])),
        band_B_mean=float(np.nanmean(res["band_B"][ev])),
        band_B_p90=float(np.nanpercentile(res["band_B"][ev], 90)),
        regret_mean=float(np.nanmean(res["regret"][ev])),
        regret_median=float(np.nanmedian(res["regret"][ev])),
    )
    if gamma is not None and not np.all(np.isnan(res["band_gamma"][ev])):
        out["band_gamma_median"] = float(np.nanmedian(res["band_gamma"][ev]))
        out["band_gamma_mean"] = float(np.nanmean(res["band_gamma"][ev]))
        out["band_gamma_p90"] = float(np.nanpercentile(res["band_gamma"][ev], 90))
        # within-fibre share of residual dispersion
        vw = float(np.nanmean(res["var_within"][ev]))
        vt = float(np.var(gamma))
        out["gamma_var_within_fibre"] = vw
        out["gamma_var_total"] = vt
        out["gamma_within_fibre_share"] = float(vw / vt) if vt > 0 else float("nan")
    amb = ev & res["amb_cert"]
    det = ev & res["det_cert"]
    for nm, msk in (("ambiguous", amb), ("determined", det)):
        if msk.sum() > 0:
            out[f"{nm}_subset"] = dict(
                n=int(msk.sum()),
                mean_abs_B=float(np.mean(np.abs(B[msk]))),
                median_abs_B=float(np.median(np.abs(B[msk]))),
                max_abs_B=float(np.max(np.abs(B[msk]))),
                frac_absB_gt_0p01=float((np.abs(B[msk]) > 0.01).mean()),
                frac_absB_gt_0p05=float((np.abs(B[msk]) > 0.05).mean()),
                band_B_median=float(np.nanmedian(res["band_B"][msk])),
                regret_mean=float(np.nanmean(res["regret"][msk])),
            )
    return out


# --------------------------------------------------------------------------- residual M
def crossfit_M(d, B):
    Zs = standardize(d["Z"])
    n = len(B)
    oof = np.full(n, np.nan)
    for tr, te in GroupKFold(n_splits=5).split(Zs, groups=d["nominal"]):
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06,
                                          l2_regularization=1.0, random_state=0)
        m.fit(Zs[tr], B[tr])
        oof[te] = m.predict(Zs[te])
    return B - oof, oof


# ------------------------------------------------------------------- concrete pairs
def strongest_pairs(Zs, d, B, r_tight, topk=8, repd=None):
    """Concrete instances of the lem:nonid construction: two deployments from different
    base conditions whose label-free evidence is closer than the replicate noise floor,
    but whose true benefit has opposite sign.  Ranked by |B_i - B_j| / distance."""
    t = cKDTree(Zs)
    pairs = t.query_pairs(r_tight, output_type="ndarray")
    if len(pairs) == 0:
        return []
    a, b = pairs[:, 0], pairs[:, 1]
    keep = (d["base"][a] != d["base"][b]) & ((B[a] > 0) != (B[b] > 0))
    a, b = a[keep], b[keep]
    if len(a) == 0:
        return []
    gap = np.abs(B[a] - B[b])
    dist = np.linalg.norm(Zs[a] - Zs[b], axis=1)
    gapstats = dict(
        n=int(len(gap)),
        gap_quantiles=dict(zip(["p50", "p90", "p99", "max"],
                               [float(x) for x in np.percentile(gap, [50, 90, 99, 100])])),
        n_gap_gt_0p01=int((gap > 0.01).sum()),
        n_gap_gt_0p02=int((gap > 0.02).sum()),
        n_gap_gt_0p05=int((gap > 0.05).sum()),
    )
    order = np.argsort(-gap)[:topk]
    out = []
    for o in order:
        i, j = int(a[o]), int(b[o])
        out.append(dict(
            i=i, j=j,
            z_distance=float(np.linalg.norm(Zs[i] - Zs[j])),
            noise_floor_r_star=None,
            cond_i=str(d["condition"][i]), method_i=str(d["method"][i]), seed_i=int(d["seed"][i]),
            cond_j=str(d["condition"][j]), method_j=str(d["method"][j]), seed_j=int(d["seed"][j]),
            B_i=float(B[i]), B_j=float(B[j]), benefit_gap=float(abs(B[i] - B[j])),
            z_distance_pctile_of_replicate_noise=(
                float((repd <= np.linalg.norm(Zs[i] - Zs[j])).mean() * 100)
                if repd is not None else None),
        ))
    return out, int(keep.sum()), int(len(pairs)), gapstats


# ---------------------------------------------------------------------------------- main
def run_benchmark(bm):
    print(f"\n{'='*78}\n{bm}\n{'='*78}")
    recs, znames, files = load(bm)
    d = parse(recs, bm)
    B = d["B"]; y = (B > 0).astype(int); Zs = standardize(d["Z"]); n = len(B)
    print(f"  n_cells={n}  frac sign(+)={y.mean():.4f}  mean B={B.mean():.4f}  sd B={B.std():.4f}")

    res = dict(benchmark=bm, n_cells=int(n), n_files=len(files), Z_names=znames,
               base_rate_sign_pos=float(y.mean()), B_mean=float(B.mean()),
               B_sd=float(B.std()), n_nominal_cells=int(len(set(d["nominal"]))),
               n_base_conditions=int(len(set(d["base"]))))

    nf, repd = noise_floor(Zs, d["nominal"])
    r_star = nf["r_star"]
    res["noise_floor"] = nf
    print(f"  noise floor r* = {r_star:.4f} (median of {nf['n_replicate_pairs']} replicate pairs); "
          f"frac of cross-cell pairs below r* = {nf['frac_background_below_r_star']:.4f}")

    print("  [P1] predictive ceiling for sign(Delta) from Z:")
    ceil_real, oof = ceiling(d, y)
    res["ceiling_real"] = ceil_real
    bk = max(ceil_real, key=lambda k: ceil_real[k]["auc"])
    res["ceiling_best_key"] = bk
    res["ceiling_best"] = ceil_real[bk]
    res["ceiling_by_protocol"] = {}
    for proto in ("loco", "loso", "grouped"):
        ks = [k for k in ceil_real if ceil_real[k]["protocol"] == proto]
        if ks:
            res["ceiling_by_protocol"][proto] = ceil_real[max(ks, key=lambda k: ceil_real[k]["auc"])]
    res["calibration_best"] = reliability(y, oof[bk])
    print(f"    BEST: {bk} AUC={ceil_real[bk]['auc']:.4f} acc={ceil_real[bk]['acc']:.4f} "
          f"ECE={res['calibration_best']['ece']:.4f}")

    print("  [P1-null] permuted labels (grouped protocol):")
    na, nc = [], []
    for _ in range(N_PERM_CEIL):
        yp = y[rng.permutation(n)]
        cn, _o = ceiling(d, yp, protocols=("grouped",), quiet=True)
        k2 = max(cn, key=lambda k: cn[k]["auc"])
        na.append(cn[k2]["auc"]); nc.append(cn[k2]["acc"])
    res["ceiling_null"] = dict(n_perm=N_PERM_CEIL, protocol="grouped",
                               auc_mean=float(np.mean(na)), auc_max=float(np.max(na)),
                               acc_mean=float(np.mean(nc)))
    print(f"    null AUC mean={np.mean(na):.4f} max={np.max(na):.4f}")

    gamma, M_cv = crossfit_M(d, B)
    res["gamma_global"] = dict(mean_abs=float(np.mean(np.abs(gamma))),
                               q90_abs=float(np.quantile(np.abs(gamma), 1 - ALPHA)),
                               sd=float(gamma.std()),
                               M_cv_r2=float(1 - np.var(gamma) / np.var(B)))
    print(f"  cross-fit M: R^2={res['gamma_global']['M_cv_r2']:.4f}  "
          f"global q90|gamma|={res['gamma_global']['q90_abs']:.4f}")

    # ---- P3/P4 neighbourhoods (cluster-robust), r* plus sensitivity radii
    res["neighbourhood"] = {}
    radii = {"p25": nf["replicate_q"]["p25"], "r_star": r_star, "p75": nf["replicate_q"]["p75"]}
    main = None
    for tag, r in radii.items():
        ns = NbrStruct(Zs, d["nominal"], r)
        nr = nbr_ambiguity(ns, B, gamma, gen=np.random.default_rng(SEED + 1))
        s = summarise_nbr(nr, B, gamma, tag=tag); s["radius"] = float(r)
        res["neighbourhood"][tag] = s
        print(f"  [P3] r={r:.4f} ({tag}): eval {s['n_evaluated']}/{n} "
              f"(med {s['median_neighbours']:.0f} nbrs / {s['median_distinct_cells']:.0f} cells)  "
              f"AMB={s['frac_ambiguous_certified']:.4f} "
              f"AMBstrong={s['frac_ambiguous_certified_strong_25_75']:.4f} "
              f"DETrelax={s['frac_determined_certified_relaxed_25_75']:.4f} "
              f"band_B={s['band_B_median']:.4f} "
              f"band_g={s.get('band_gamma_median', float('nan')):.4f}")
        if tag == "r_star":
            main = (ns, nr, s)

    # ---- method-blind robustness: exclude every neighbour sharing the base condition
    ns_b = NbrStruct(Zs, d["base"], r_star)
    nr_b = nbr_ambiguity(ns_b, B, gamma, gen=np.random.default_rng(SEED + 2))
    s_b = summarise_nbr(nr_b, B, gamma, tag="r_star_base_excluded")
    s_b["radius"] = float(r_star)
    res["neighbourhood"]["r_star_base_excluded"] = s_b
    print(f"  [P3-strict] exclude same base condition across methods: "
          f"eval {s_b['n_evaluated']}/{n} AMB={s_b['frac_ambiguous_certified']:.4f} "
          f"DET={s_b['frac_determined_certified']:.4f} band_g={s_b.get('band_gamma_median', float('nan')):.4f}")

    ns, nr, s_main = main

    # ---- P5 null with identical geometry
    print("  [P5] neighbourhood null (labels permuted, geometry fixed):")
    keys = ["frac_ambiguous_certified", "frac_ambiguous_certified_strong_25_75",
            "frac_ambiguous_point", "frac_ambiguous_strict_25_75",
            "frac_determined_certified", "frac_determined_certified_relaxed_25_75",
            "band_B_median", "regret_mean"]
    acc = collections.defaultdict(list)
    for _ in range(N_PERM_NBR):
        perm = rng.permutation(n)
        nrp = nbr_ambiguity(ns, B[perm], gamma[perm], nboot=120,
                            gen=np.random.default_rng(SEED + 3))
        sp = summarise_nbr(nrp, B[perm], gamma[perm])
        for k in keys:
            acc[k].append(sp[k])
        acc["band_gamma_median"].append(sp.get("band_gamma_median", np.nan))
    res["neighbourhood_null"] = {k: dict(mean=float(np.nanmean(v)), sd=float(np.nanstd(v)),
                                         lo=float(np.nanmin(v)), hi=float(np.nanmax(v)))
                                 for k, v in acc.items()}
    res["neighbourhood_null"]["n_perm"] = N_PERM_NBR
    for k in keys:
        v = acc[k]
        p_le = (1 + sum(1 for x in v if x <= s_main[k])) / (len(v) + 1)   # real unusually LOW
        p_ge = (1 + sum(1 for x in v if x >= s_main[k])) / (len(v) + 1)   # real unusually HIGH
        res["neighbourhood_null"][k]["real"] = float(s_main[k])
        res["neighbourhood_null"][k]["perm_p_real_below_null"] = float(p_le)
        res["neighbourhood_null"][k]["perm_p_real_above_null"] = float(p_ge)
        res["neighbourhood_null"][k]["perm_p_min_achievable"] = float(1 / (len(v) + 1))
        print(f"    {k:40s} real={s_main[k]:.4f}  null={np.mean(v):.4f}+-{np.std(v):.4f}  "
              f"p(real<null)={p_le:.4f} p(real>null)={p_ge:.4f}")
    res["neighbourhood_null"]["note"] = (
        "A global label permutation drives every neighbourhood rate to the base rate "
        "(0.74 / 0.76). It is therefore the correct null for the [0.05,0.95] certificates "
        "(base rate sits inside that band, so the null is ~all-ambiguous) but NOT for the "
        "[0.25,0.75] certificates (base rate sits just outside that band, so the null is "
        "mechanically ~0 there). Read the [0.25,0.75] numbers descriptively, not against "
        "this null.")

    # ---- operational reading
    ev = nr["evaluated"]; amb = ev & nr["amb_cert"]; det = ev & nr["det_cert"]
    tot_absB = float(np.abs(B).sum())
    res["operational"] = dict(
        frac_of_all_cells_ambiguous=float(amb.sum() / n),
        frac_of_evaluated_ambiguous=float(amb.sum() / max(1, ev.sum())),
        amb_mean_abs_B=float(np.mean(np.abs(B[amb]))) if amb.sum() else None,
        amb_max_abs_B=float(np.max(np.abs(B[amb]))) if amb.sum() else None,
        amb_frac_absB_gt_0p02=float((np.abs(B[amb]) > 0.02).mean()) if amb.sum() else None,
        amb_frac_absB_gt_0p05=float((np.abs(B[amb]) > 0.05).mean()) if amb.sum() else None,
        share_of_abs_B_mass_in_ambiguous=float(np.abs(B[amb]).sum() / tot_absB) if amb.sum() else None,
        irreducible_regret_mean_all_evaluated=float(np.nanmean(nr["regret"][ev])),
        irreducible_regret_mean_ambiguous=float(np.nanmean(nr["regret"][amb])) if amb.sum() else None,
        # decision-yield ceiling of any label-free frontier rule at the noise floor
        yield_ceiling_upper=float(1 - amb.sum() / max(1, ev.sum())),
        yield_ceiling_lower=float((ev & nr["det_cert_relaxed"]).sum() / max(1, ev.sum())),
        frac_undecided=float(1 - amb.sum() / max(1, ev.sum()) - det.sum() / max(1, ev.sum())),
    )
    print(f"  [op] ambiguous {res['operational']['frac_of_evaluated_ambiguous']:.4f} of evaluated"
          f" ({res['operational']['frac_of_all_cells_ambiguous']:.4f} of all cells);"
          f" |Delta| mass in ambiguous region = {res['operational']['share_of_abs_B_mass_in_ambiguous']};"
          f" irreducible regret = {res['operational']['irreducible_regret_mean_all_evaluated']:.5f};"
          f" yield ceiling in [{res['operational']['yield_ceiling_lower']:.3f},"
          f" {res['operational']['yield_ceiling_upper']:.3f}]")

    # ---- concrete pairs at a strict radius
    r_tight = nf["replicate_q"]["p10"]
    sp = strongest_pairs(Zs, d, B, r_tight, topk=8, repd=repd)
    if sp:
        pairs, n_opp, n_all, gapstats = sp
        for p_ in pairs:
            p_["noise_floor_r_star"] = r_star
            p_["r_tight_p10_replicate"] = float(r_tight)
        res["concrete_pairs"] = dict(
            r_tight=float(r_tight), n_pairs_within_r_tight=n_all,
            n_opposite_sign_diff_base_condition=n_opp, gap_stats=gapstats, top=pairs)
        print(f"  [pairs] within r={r_tight:.4f} (p10 of replicate noise): {n_all} pairs, "
              f"{n_opp} with opposite sign AND different base condition")
        if pairs:
            p0 = pairs[0]
            print(f"    strongest: d(Z)={p0['z_distance']:.4f}  "
                  f"B={p0['B_i']:+.4f} vs {p0['B_j']:+.4f}  gap={p0['benefit_gap']:.4f}")
    else:
        res["concrete_pairs"] = dict(r_tight=float(r_tight), top=[])
    res["concrete_pairs"]["definition"] = (
        "pairs of deployment cells from DIFFERENT base conditions whose standardized-Z "
        "evidence vectors are closer than the 10th percentile of the same-cell replicate "
        "distance, but whose true benefit Delta has opposite sign")
    return res


def main():
    out = dict(meta=dict(
        script=os.path.abspath(__file__), seed=SEED, alpha=ALPHA,
        min_neighbours=MIN_NBRS, min_distinct_cells=MIN_CLUSTERS,
        ambiguity_band=[AMB_LO, AMB_HI], n_cluster_bootstrap=N_BOOT,
        n_perm_neighbourhood=N_PERM_NBR, n_perm_ceiling=N_PERM_CEIL,
        label_discipline=("B / a_oracle / oracle_action / regime are labels; used only as "
                          "evaluation targets. Distance metric, neighbourhood construction "
                          "and all features are label-free (Z + protocol identifiers)."),
        note=("nominal deployment cell = condition string without the replicate index, "
              "crossed with method. Neighbours from the same nominal cell are excluded, "
              "and intervals on Pr(sign=+1 | Z in N) are cluster bootstraps over distinct "
              "nominal cells, so pseudo-replication cannot manufacture ambiguity."),
    ))
    for bm in ("cifar10c", "imagenetc"):
        out[bm] = run_benchmark(bm)

    try:
        eb = json.load(open(f"{ROOT}/frontier_sweep_v1/beta_estimability/episode_beta_results.json"))
        agg = collections.defaultdict(list)
        for r in eb["rows"]:
            agg[(r["dataset"], r["estimator"])].append(r["beta_conformal"])
        cmp = {}
        for (ds, est), v in agg.items():
            cmp[f"episode_beta_hat|{ds}|{est}"] = dict(
                n=len(v), mean=float(np.mean(v)), median=float(np.median(v)),
                lo=float(np.min(v)), hi=float(np.max(v)))
        for bm in ("cifar10c", "imagenetc"):
            nb = out[bm]["neighbourhood"]["r_star"]
            cmp[f"empirical_fibre_radius|{bm}"] = dict(
                on_B_median=nb["band_B_median"], on_B_p90=nb["band_B_p90"],
                on_gamma_median=nb.get("band_gamma_median"),
                on_gamma_p90=nb.get("band_gamma_p90"),
                global_q90_abs_gamma=out[bm]["gamma_global"]["q90_abs"],
                within_fibre_share_of_gamma_variance=nb.get("gamma_within_fibre_share"))
            bg = np.mean([r["beta_conformal"] for r in eb["rows"]
                          if r["dataset"] == bm and r["estimator"] == "M_gbm"])
            lg = nb.get("band_gamma_median")
            if lg:
                cmp[f"ratio_episode_beta_over_local_fibre_radius|{bm}|M_gbm"] = float(bg / lg)
        out["beta_comparison"] = cmp
    except Exception as e:
        out["beta_comparison"] = dict(error=repr(e))

    p = os.path.join(HERE, "necessity_ceiling_results.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(f"\nwrote {p}")
    return out


if __name__ == "__main__":
    main()
