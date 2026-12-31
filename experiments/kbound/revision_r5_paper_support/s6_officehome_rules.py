#!/usr/bin/env python3
"""S6 - Office-Home: KGA, the point rule, fixed policies and one-feature rules, with paired intervals.

STATUS. Retrospective. Added in revision, after the primary results were known; every record had
already been opened and scored. Throw-away scripts of an earlier census had already computed many
of these comparisons, so the design below was fixed before this script was run but NOT blind to the
likely results. Everything conditions on ONE Office-Home source checkpoint (source Real World,
seed 0), three target domains (Art, Clipart, Product) and one image pool per domain. No interval
here covers a new checkpoint, benchmark or domain.

RULES (B = measured accuracy benefit; p = predicted benefit; e = conformal radius, alpha = 0.10)
  kga     ADAPT if p - e > 0; FREEZE if p + e < 0; else ABSTAIN (keeps the frozen model).
  point   ADAPT if p > 0, else FREEZE. The same predictor as kga, without the interval: an ablation.
  adapt / freeze   always-adapt / always-freeze.
  fixed   per candidate, the better of adapt and freeze on the development (validation) cells,
          i.e. ADAPT iff their mean B is > 0 (e10's rule).
Regret = mean over cells of max(B,0) - B*[ADAPT], in percentage points (pp). Non-beneficial ADAPT:
B <= 0. Strictly harmful ADAPT: B < 0. False FREEZE: FREEZE with B >= 0. Missed helpful: B > 0 and
not ADAPT. Inclusion: |p - B| <= e.

DESIGNS (records and partitions of revision_r1/e10_natural_heldout.py; 14 candidates, 490 cells)
  val_to_test     per candidate: fit on validation cells of stream seed 0, calibrate on validation
                  cells of stream seed 1 (exact-rank split conformal), score all test cells.
  heldout_domain  the same, with the scored domain absent from fitting, calibration and "fixed".
Regressor: 250 trees, depth 2, rate 0.05, subsample 0.8; random_state 0 is the reported run and
random_state 0..99 gives ranges. Ranges over regressor seeds are not confidence intervals.
Secondary, labelled "point_all_dev": the point rule refitted on ALL development cells (both stream
seeds). It has the same data as "fixed" and the one-feature rules; it is not KGA's predictor.

1. REPRODUCTION. Regret and counts for each rule; comparison with the stored e10 summary (Linux,
   scikit-learn 1.8.0). At seed 0 this file's KGA must equal e10's own functions run here.
2. PAIRED GAPS, comparator regret minus subject regret (positive favours the subject), subject KGA,
   against freeze, adapt and fixed. 95% percentile cluster bootstrap, 10,000 replicates, fixed
   random generator; whole clusters are drawn with replacement and the gap is sum / count. Units,
   reported separately: "cells18" = domain x composition x regime (pooled over stream seeds and
   candidates); "cand" = the candidates. Domains: the three per-domain gaps, and only whether all
   three have the same strict sign. The two units are not crossed: neither interval covers both
   sources of variation. No multiplicity correction. An interval "excludes zero" if its end is
   beyond 1e-12.
   Subsets: all; no_labelshift (drops "labelshift", the target-prior logit adjustment);
   no_prior_correction (also drops "conservative", its damped and clipped version);
   no_sar_online_aggressive; no_labelshift_no_sar_online_aggressive (dependence checks).
   Intervals are computed at every regressor seed; the number of seeds whose interval lies above or
   below zero is reported. The stored e10 file has only per-candidate summaries, so for the stored
   run only the "cand" interval of KGA's gaps can be computed; it is.
3. POINT RULE. The same quantities, subject point (and point_all_dev), also against KGA.
4. SAFETY AT MATCHED EXPOSURE. KGA's non-beneficial count among its ADAPT cells against (i) the
   fixed policy's count among the cells it adapts; (ii) 10,000 random draws that take, for each
   candidate, as many cells as KGA adapted, uniformly without replacement from the cells the fixed
   policy adapts for that candidate (drawn as hypergeometric counts, the exact law of that draw).
   If KGA adapts more cells of a candidate than fixed does, all of fixed's are taken and the
   shortfall is reported. Reported: mean and the share of draws with a count <= KGA's. This share is
   a description with cells treated as exchangeable within candidate, not a test at that level.
   Also computed for the stored e10 counts. For attribution: the non-beneficial count among the
   top-n cells by point prediction, n = KGA's number of ADAPT cells.
5. ONE-FEATURE RULES (disclosure). For update_norm, entropy_drop and conf_drop: per candidate, a
   threshold and a direction chosen to minimise development regret on all development cells, no
   test labels used. Cuts are midpoints between sorted distinct values. A constant policy (the better of
   adapt and freeze) is kept unless a cut has strictly lower development regret; ties between cuts
   go to the widest gap between neighbouring values, then ADAPT-above, then the lowest cut.
   "best_of_three" picks, per candidate, the feature with the lowest development regret (ties in the
   order listed). Gaps are given with subjects point, point_all_dev and kga; a positive gap means
   the one-feature rule had higher regret.
6. LOCKED SINGLE-CANDIDATE PANELS (SAR online aggressive; 35 cells, stream seeds 0-1; replication
   54 cells, stream seeds 2-4). Rules from the STORED canonical predictions and radii (scikit-learn
   1.8.0): these are the reported values. Bootstrap unit: the 9 domain x composition groups. The
   canonical method (fit on all validation cells of that panel, exact-rank leave-one-out radius) is
   also refitted here for regressor seeds 0..99. Held-out domain: not stored, so refitted from the
   stored features with the scored domain's validation cells removed, same method. One-feature rules
   as in 5. The two panels share the checkpoint and the image pools; the replication changes streams
   only. The candidate was locked on validation cells after earlier searches on the same data.

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3.11 experiments/kbound/revision_r5_paper_support/s6_officehome_rules.py
"""
from __future__ import annotations

import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.ensemble import GradientBoostingRegressor

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
KB = HERE.parent
sys.path.insert(0, str(KB / "revision_r1"))
import e10_natural_heldout as e10  # noqa: E402  (guarded main; importing writes nothing)

PANELS = KB / "results/reconciled_panels_v1"
OH = PANELS / "source/officehome"
NSEED, NBOOT, NDRAW, TOL = 100, 10_000, 10_000, 1e-12
GBRT = dict(n_estimators=250, max_depth=2, learning_rate=0.05, subsample=0.8)
SAR, LS = "sar_online_aggressive", "labelshift"
DESIGNS = {"val_to_test": "officehome_validation_to_test", "heldout_domain": "officehome_heldout_domain"}
SUBSETS = {"all": (), "no_labelshift": (LS,), "no_prior_correction": (LS, "conservative"),
           "no_sar_online_aggressive": (SAR,), "no_labelshift_no_sar_online_aggressive": (LS, SAR)}
FEATURES = ("update_norm", "entropy_drop", "conf_drop")
LOCKED = {"primary_35": ("primary", "seed01"), "replication_54": ("test_stream_seed_replication", "seed234")}


def load(name):
    return json.loads((OH / name).read_text())["records"]


def XY(q):
    return np.array([r["Z"] for r in q], float), np.array([r["B"] for r in q], float)


def fit(q, seed):
    return GradientBoostingRegressor(random_state=seed, **GBRT).fit(*XY(q))


def radius(res):
    """Exact-rank order statistic (as e10.gate and scripts/reconcile_result_panels.py)."""
    k = int(np.ceil((len(res) + 1) * (1 - e10.ALPHA)))
    return float(np.sort(res)[k - 1]) if k <= len(res) else float("inf")


# ---------- predictions (one regressor seed) ----------
def blocks(design):
    """(development cells, scored cells) per candidate, and per scored domain when held out."""
    val, test = load("calibration_seed01.json"), load("test_seed01.json")
    for c in sorted({r["candidate"] for r in val}):
        v, t = [r for r in val if r["candidate"] == c], [r for r in test if r["candidate"] == c]
        for d in (sorted({r["domain"] for r in t}) if design == "heldout_domain" else [None]):
            yield [r for r in v if r["domain"] != d], [r for r in t if d is None or r["domain"] == d]


def locked_blocks(tag, held):
    val, test = ([r for r in load(f"{k}_{tag}.json") if r["candidate"] == SAR] for k in ("calibration", "test"))
    for d in (sorted({r["domain"] for r in test}) if held else [None]):
        yield [r for r in val if r["domain"] != d], [r for r in test if d is None or r["domain"] == d]


def predict(seed):
    out = {}
    for design in DESIGNS:
        p, e, q = [], [], []
        for dev, t in blocks(design):
            m = fit([r for r in dev if r["seed"] == 0], seed)
            Xc, Yc = XY([r for r in dev if r["seed"] == 1])
            Xt = XY(t)[0]
            p += list(m.predict(Xt))
            e += [radius(np.abs(m.predict(Xc) - Yc))] * len(t)
            q += list(fit(dev, seed).predict(Xt))
        out[design] = (p, e, q)
    for name, (_, tag) in LOCKED.items():
        for held in (False, True):
            p, e = [], []
            for dev, t in locked_blocks(tag, held):
                X, Y = XY(dev)
                loo = [fit(dev[:i] + dev[i + 1:], seed).predict(X[i:i + 1])[0] for i in range(len(dev))]
                p += list(fit(dev, seed).predict(XY(t)[0]))
                e += [radius(np.abs(np.array(loo) - Y))] * len(t)
            out[f"{name}{'_heldout_domain' if held else ''}"] = (p, e)
    return out


# ---------- rules that do not use the regressor ----------
def feature_names():
    d = json.loads((PANELS / "canonical_panel_results.json").read_text())
    return d["panels"]["officehome"]["primary"]["evidence_contract"]["feature_names"]


def stump(v, B):
    """(development regret, cut, sign); sign 0 = constant policy with cut 1 (adapt) or 0 (freeze)."""
    reg = lambda a: float((np.maximum(B, 0) - B * a).mean())  # noqa: E731
    const = float(B.mean() > 0)
    base = reg(np.full(len(B), const))
    u = np.unique(v)
    opts = [(reg(s * (v - (a + b) / 2) > 0), -(b - a), -s, (a + b) / 2) for a, b in zip(u[:-1], u[1:], strict=True) for s in (1, -1)]
    if not opts:
        return base, const, 0
    low = min(o[0] for o in opts)
    if low >= base - TOL:
        return base, const, 0
    r, _, ns, cut = min((o for o in opts if o[0] <= low + TOL), key=lambda o: o[1:])
    return r, cut, -ns


def static_rules(bl):
    names = feature_names()
    acts = {k: [] for k in ("fixed", *(f"one_{f}" for f in FEATURES), "one_best_of_three")}
    recs, info = [], []
    for dev, t in bl:
        (X, B), Xt = XY(dev), XY(t)[0]
        recs += t
        acts["fixed"] += [bool(B.mean() > 0)] * len(t)
        got = {}
        for f in FEATURES:
            j = names.index(f)
            r, cut, s = stump(X[:, j], B)
            got[f] = (r, [bool(cut)] * len(t) if s == 0 else list(s * (Xt[:, j] - cut) > 0))
            acts[f"one_{f}"] += got[f][1]
            info.append(dict(candidate=t[0]["candidate"], scored_domain=t[0]["domain"] if len({x["domain"] for x in t}) == 1 else "all", feature=f,
                             development_regret_pp=100 * r, rule=("always adapt" if cut else "always freeze") if s == 0 else f"ADAPT if {f} {'>' if s > 0 else '<'} {cut:.6g}"))
        pick = min(FEATURES, key=lambda f: round(got[f][0], 12))
        acts["one_best_of_three"] += got[pick][1]
    B = np.array([r["B"] for r in recs], float)
    acts = {k: np.array(v, bool) for k, v in acts.items()}
    acts |= dict(adapt=np.ones(len(B), bool), freeze=np.zeros(len(B), bool))
    return recs, B, acts, info


# ---------- scoring ----------
def score(B, a, f=None):
    """f = FREEZE mask; for two-action rules it is the complement of ADAPT."""
    f = ~a if f is None else f
    return dict(regret_pp=float(100 * (np.maximum(B, 0) - B * a).mean()), adapt=int(a.sum()), freeze=int(f.sum()), abstain=int((~a & ~f).sum()),
                non_beneficial_adapt=int((a & (B <= 0)).sum()), strictly_harmful_adapt=int((a & (B < 0)).sum()),
                false_freeze=int((f & (B >= 0)).sum()), missed_helpful=int((~a & (B > 0)).sum()))


class Boot:
    """Percentile cluster bootstrap with one fixed set of draws per clustering."""

    def __init__(self, keys):
        self.lab, self.inv = np.unique(np.array(["|".join(k) for k in keys]), return_inverse=True)
        n = len(self.lab)
        idx = np.random.default_rng(20261227).integers(0, n, (NBOOT, n))
        self.w = np.stack([(idx == g).sum(1) for g in range(n)], 1).astype(float)
        self.size = np.bincount(self.inv).astype(float)

    def __call__(self, d):
        x = self.w @ np.bincount(self.inv, weights=d, minlength=len(self.lab)) / (self.w @ self.size)
        return [float(100 * z) for z in np.quantile(x, [0.025, 0.975])]


def side(ci):
    return "above" if ci[0] > 100 * TOL else "below" if ci[1] < -100 * TOL else "includes zero"


def gap(B, subject, comparator, boots, dom):
    d = B * subject - B * comparator  # = comparator regret - subject regret
    by = {k: float(100 * d[dom == k].mean()) for k in np.unique(dom)}
    s = {int(np.sign(v)) if abs(v) > 100 * TOL else 0 for v in by.values()}
    o = dict(gap_pp=float(100 * d.mean()), by_domain_pp=by, all_domains_same_sign=len(s) == 1 and 0 not in s)
    for k, b in boots.items():
        o[f"ci95_{k}"] = b(d)
        o[f"zero_{k}"] = side(o[f"ci95_{k}"])
    return o


def spread(x):
    return dict(min=float(np.min(x)), median=float(np.median(x)), max=float(np.max(x)))


def reference(n_kga, n_pool, bad_pool, observed, seed=0):
    """Item 4 (ii): per-candidate matched random draws from the fixed policy's ADAPT cells."""
    rng = np.random.default_rng(seed)
    tot, short = np.zeros(NDRAW, int), 0
    for n, m, b in zip(n_kga, n_pool, bad_pool, strict=True):
        k = min(n, m)
        short += n - k
        if k:
            tot += rng.hypergeometric(b, m - b, k, NDRAW)
    return dict(reference_mean=float(tot.mean()), share_at_or_below_kga=float((tot <= observed).mean()), shortfall_cells=int(short))


def safety(B, cand, a, p, fixed):
    cs = np.unique(cand)
    cnt = lambda m: [int((m & (cand == c)).sum()) for c in cs]  # noqa: E731
    obs, obs_s = int((a & (B <= 0)).sum()), int((a & (B < 0)).sum())
    top = np.argsort(-p, kind="stable")[:int(a.sum())]
    o = dict(kga_adapt=int(a.sum()), kga_non_beneficial=obs, kga_strictly_harmful=obs_s, fixed_adapt=int(fixed.sum()),
             fixed_non_beneficial=int((fixed & (B <= 0)).sum()), fixed_strictly_harmful=int((fixed & (B < 0)).sum()),
             kga_adapt_outside_fixed=int((a & ~fixed).sum()), top_n_point_non_beneficial=int((B[top] <= 0).sum()))
    o |= reference(cnt(a), cnt(fixed), cnt(fixed & (B <= 0)), obs)
    o["strictly_harmful_reference"] = reference(cnt(a), cnt(fixed), cnt(fixed & (B < 0)), obs_s)
    return o


def analyse(recs, B, stat, preds, units, subsets, report=None):
    """All scores and gaps for one design. preds: list over regressor seeds of (p, e[, p_all_dev]).
    report: optional (p, e) that replaces regressor seed 0 as the reported run (stored predictions)."""
    cand, dom = (np.array([r[k] for r in recs]) for k in ("candidate", "domain"))
    ones = [k for k in stat if k.startswith("one_")]

    def rules(P):
        p, e = np.array(P[0]), np.array(P[1])
        r = dict(stat, kga=p - e > 0, point=p > 0)
        if len(P) > 2:
            r["point_all_dev"] = np.array(P[2]) > 0
        return p, e, r

    runs = ([report] if report else []) + list(preds)
    prep = [rules(P) for P in runs]
    off = 1 if report else 0
    learned = [k for k in ("kga", "point", "point_all_dev") if k in prep[-1][2]]
    out = {}
    for sname, drop in subsets.items():
        i = ~np.isin(cand, drop)
        boots = {u: Boot([tuple(r[k] for k in ks) for r, z in zip(recs, i, strict=True) if z]) for u, ks in units.items()}
        so = dict(n=int(i.sum()), dropped=list(drop), helpful=int((B[i] > 0).sum()), zero=int((B[i] == 0).sum()), harmful=int((B[i] < 0).sum()), rules={}, gaps={})
        for k in stat:
            so["rules"][k] = score(B[i], stat[k][i])
        for k in learned:
            sc = []
            for p, e, r in prep:
                if k not in r:
                    sc.append(None)
                    continue
                x = score(B[i], r[k][i], (p + e < 0)[i] if k == "kga" else None)
                if k == "kga":
                    x |= dict(inclusion_pct=float(100 * (np.abs(p - B) <= e)[i].mean()), mean_radius_pp=float(100 * e[i].mean()))
                sc.append(x)
            so["rules"][k] = dict(sc[0], over_regressor_seeds={m: spread([x[m] for x in sc[off:]]) for m in sc[0]})
        pairs = [(s, c) for s in learned for c in ("freeze", "adapt", "fixed", *(["kga"] if s != "kga" else []), *ones)]
        for s, c in pairs:
            gs = [gap(B[i], r[s][i], r[c][i], boots, dom[i]) for _, _, r in prep]
            z = gs[off:]
            gs[0]["over_regressor_seeds"] = dict(gap_pp=spread([g["gap_pp"] for g in z]), seeds=len(z), gap_positive=sum(g["gap_pp"] > 100 * TOL for g in z),
                                                all_domains_same_sign=sum(g["all_domains_same_sign"] for g in z),
                                                **{f"{u}_{w}_zero": sum(g[f"zero_{u}"] == w for g in z) for u in units for w in ("above", "below")})
            so["gaps"][f"{s} vs {c}"] = gs[0]
        out[sname] = so
    return out, prep


def stored_run(key, recs, B, fixed):
    """Quantities of the stored e10 summary that need no per-cell record."""
    j = json.loads((KB / "revision_r1/results/e10_natural_heldout.json").read_text())[key]
    cs = sorted(j["by_candidate"])
    S = [j["by_candidate"][c] for c in cs]
    s = j["pooled"]
    o = dict(kga=dict(regret_pp=100 * s["regret_kga"], adapt=s["adapt"], freeze=s["freeze"], abstain=s["abstain"], non_beneficial_adapt=s["false_adapt"],
                      false_freeze=s["false_freeze"], inclusion_pct=100 * s["inclusion"]),
             adapt_regret_pp=100 * s["regret_adapt"], freeze_regret_pp=100 * s["regret_freeze"], fixed_regret_pp=100 * s["regret_fixed"],
             fixed_adapt=s["fixed_adapt"], fixed_non_beneficial=s["fixed_false_adapt"], fixed_missed_helpful=s["fixed_false_freeze"], gaps={})
    for sname, drop in SUBSETS.items():
        q = [(c, x) for c, x in zip(cs, S, strict=True) if c not in drop]
        b = Boot([(c,) for c, _ in q])
        assert list(b.lab) == [c for c, _ in q] and len({x["n"] for _, x in q}) == 1
        for name in ("freeze", "adapt", "fixed"):
            d = np.array([x[f"regret_{name}"] - x["regret_kga"] for _, x in q])
            ci = b(d)
            o["gaps"][f"{sname}: kga vs {name}"] = dict(gap_pp=float(100 * d.mean()), ci95_cand=ci, zero_cand=side(ci))
    cand = np.array([r["candidate"] for r in recs])
    assert [int((fixed & (cand == c)).sum()) for c in cs] == [x["fixed_adapt"] for x in S]
    assert [int((fixed & (B <= 0) & (cand == c)).sum()) for c in cs] == [x["fixed_false_adapt"] for x in S]
    o["matched_exposure"] = reference([x["adapt"] for x in S], [x["fixed_adapt"] for x in S], [x["fixed_false_adapt"] for x in S], s["false_adapt"])
    return o


def main():
    t0 = time.time()
    preds = []
    with ProcessPoolExecutor(6) as ex:
        for s, r in enumerate(ex.map(predict, range(NSEED))):
            preds.append(r)
            if s % 10 == 9:
                print(f"[progress] {s + 1}/{NSEED} regressor seeds, {time.time() - t0:.0f} s", flush=True)

    e10_here = dict(zip(DESIGNS, e10.officehome(), strict=True))
    out, locked = {}, {}
    for design, key in DESIGNS.items():
        recs, B, stat, info = static_rules(blocks(design))
        res, prep = analyse(recs, B, stat, [p[design] for p in preds], {"cells18": ("domain", "comp", "regime"), "cand": ("candidate",)}, SUBSETS)
        ref = e10.pooled(e10_here[design])  # check: e10's own code, this machine, seed 0
        k = res["all"]["rules"]["kga"]
        assert (k["adapt"], k["freeze"], k["abstain"], k["non_beneficial_adapt"], k["false_freeze"]) == tuple(ref[x] for x in ("adapt", "freeze", "abstain", "false_adapt", "false_freeze"))
        assert abs(k["regret_pp"] - 100 * ref["regret_kga"]) < 1e-9 and abs(res["all"]["rules"]["fixed"]["regret_pp"] - 100 * ref["regret_fixed"]) < 1e-9
        cand, dom = (np.array([r[x] for r in recs]) for x in ("candidate", "domain"))
        saf = [safety(B, cand, r["kga"], p, r["fixed"]) for p, _, r in prep]
        saf[0]["over_regressor_seeds"] = {m: spread([x[m] for x in saf]) for m in saf[0] if m != "strictly_harmful_reference"}
        saf[0]["over_regressor_seeds"]["seeds_share_at_or_below_0.05"] = sum(x["share_at_or_below_kga"] <= 0.05 for x in saf)
        r0 = prep[0][2]
        out[design] = dict(
            subsets=res, safety_matched_exposure=saf[0], stored_e10_run=stored_run(key, recs, B, stat["fixed"]),
            by_candidate={c: {n: score(B[cand == c], r0[n][cand == c]) for n in ("kga", "point", "fixed", "adapt")} for c in np.unique(cand)},
            kga_adapt_by_domain={d: int((r0["kga"] & (dom == d)).sum()) for d in np.unique(dom)}, one_feature_rules=info)
        for c, v in out[design]["by_candidate"].items():  # KGA's FREEZE needs the radius
            p, e, _ = prep[0]
            m = cand == c
            v["kga"] = score(B[m], r0["kga"][m], (p + e < 0)[m])
        print(f"[progress] {design} scored, {time.time() - t0:.0f} s", flush=True)

    canon = json.loads((PANELS / "canonical_panel_results.json").read_text())
    for name, (pk, tag) in LOCKED.items():
        for held in (False, True):
            nm = f"{name}{'_heldout_domain' if held else ''}"
            recs, B, stat, info = static_rules(locked_blocks(tag, held))
            rep = None
            if not held:
                q = canon["panels"]["officehome"][pk]["records"]
                kf = lambda r: (r["domain"], r["comp"], r["regime"], r["seed"])  # noqa: E731
                by = {kf(r): r for r in q}
                assert len(by) == len(recs) and all(by[kf(r)]["B"] == r["B"] for r in recs)
                rep = ([by[kf(r)]["delta_hat"] for r in recs], [by[kf(r)]["epsilon"] for r in recs])
            res, prep = analyse(recs, B, stat, [p[nm] for p in preds], {"groups9": ("domain", "comp")}, {"all": ()}, rep)
            locked[nm] = dict(reported_run="stored canonical predictions and radii (scikit-learn 1.8.0)" if rep else "refitted here, regressor seed 0; no stored counterpart",
                              **res["all"], one_feature_rules=info)
            if rep:
                st = canon["panels"]["officehome"][pk]["exact_rank_transfer_score"]
                k = res["all"]["rules"]["kga"]
                assert (k["adapt"], k["freeze"], k["abstain"]) == tuple(st[f"{x}_count"] for x in ("adapt", "freeze", "abstain")) and abs(k["regret_pp"] - 100 * st["regret"]["kga"]) < 1e-9
                p, e, r = prep[1]
                locked[nm]["refit_here_seed0"] = {n: score(B, r[n], (p + e < 0) if n == "kga" else None) for n in ("kga", "point")}

    payload = dict(
        analysis="S6", status="RETROSPECTIVE; added in revision after the primary results were known; one source checkpoint",
        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, scikit_learn=sklearn.__version__),
        platform=dict(system=platform.system(), machine=platform.machine()),
        alpha=e10.ALPHA, gbrt=GBRT, regressor_seeds=[0, NSEED - 1], bootstrap_replicates=NBOOT, matched_draws=NDRAW,
        gap_sign="comparator regret minus subject regret; 'S vs C': positive favours S", units="regret, gaps and intervals in percentage points",
        label_shift_correction_candidates=dict(labelshift="target-prior logit adjustment", conservative="damped and clipped version of it"),
        designs=out, locked_single_candidate_panels=locked)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/s6_officehome_rules.json").write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n")

    def table(name, s):
        print(f"\n== {name}: n={s['n']} (+{s['helpful']} 0:{s['zero']} -{s['harmful']})")
        for k, v in s["rules"].items():
            o = v.get("over_regressor_seeds")
            rg = lambda m, f="g": f"[{o[m]['min']:{f}},{o[m]['max']:{f}}]" if o else ""  # noqa: E731,B023
            inc = f" incl {v['inclusion_pct']:.1f}{rg('inclusion_pct', '.1f')}" if k == "kga" else ""
            print(f"  {k:19} regret {v['regret_pp']:.3f}{rg('regret_pp', '.3f')} A{v['adapt']}{rg('adapt')} F{v['freeze']}{rg('freeze')} U{v['abstain']}{rg('abstain')} "
                  f"B<=0:{v['non_beneficial_adapt']}{rg('non_beneficial_adapt')} B<0:{v['strictly_harmful_adapt']}{rg('strictly_harmful_adapt')} "
                  f"fF{v['false_freeze']}{rg('false_freeze')} missed {v['missed_helpful']}{rg('missed_helpful')}{inc}")
        for k, g in s["gaps"].items():
            o = g["over_regressor_seeds"]
            cis = "  ".join(f"{u[5:]} [{g[u][0]:.3f},{g[u][1]:.3f}] seeds >0:{o[u[5:] + '_above_zero']} <0:{o[u[5:] + '_below_zero']}" for u in g if u.startswith("ci95_"))
            print(f"  gap {k:34} {g['gap_pp']:+.3f} [{o['gap_pp']['min']:+.3f},{o['gap_pp']['max']:+.3f}]  {cis}  3 domains same sign: {g['all_domains_same_sign']} ({o['all_domains_same_sign']} seeds) "
                  + "/".join(f"{x:+.2f}" for x in g["by_domain_pp"].values()))

    for d, v in out.items():
        for sname, s in v["subsets"].items():
            table(f"{d} / {sname}", s)
        print("  stored e10 run:", json.dumps(v["stored_e10_run"]))
        print("  safety:", json.dumps(v["safety_matched_exposure"]))
        print("  KGA ADAPT by domain:", v["kga_adapt_by_domain"])
    for d, v in locked.items():
        table(f"locked {d} ({v['reported_run']})", v)
        print("  refit here, seed 0:", json.dumps(v.get("refit_here_seed0")))
    print(f"\nrun time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
