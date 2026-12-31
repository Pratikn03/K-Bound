"""Part B of PLAN.md: TTA/ALine-style, MORPHEUS-style, POEM, POEM-monitor-style and the six published estimators as decision rules.

All methods are our own implementations of published definitions; names, choices and deviations are in METHODS.md.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from c100_base import (AB, BLOCK_NAMES, BOOT_SEED, CANDS, CFG, FEW, K_CLASSES, N_POOL, NAME, NUMBER, PUB, SETTINGS, SEVERITIES, STRENGTHS, TYPES, CI, _stable_order, compare, cut, decide, panel,
                       points, summary, take, types_of)
from c100_data import LONG, MAIN_RUNS, MORPHEUS_KEYS, RATES, open_store
from c100_gate import act, fit_designs, measure
from scipy import stats
from scipy.special import ndtr, ndtri

ME = "c100_methods"
FROZEN_SET = slice(9, 20)                                # V: epochs 50, 55, ..., 100 of the 20 training checkpoints
IID = np.array(["|iid|" in f"|{x}" for x in SETTINGS])


# ================================================================ intervals over types where the types may have unequal numbers of rows
def type_interval(types, values, seed, scale=1.0):
    """Mean over the types of the type means, with both intervals. Types without a row are left out."""
    names = [t for t in TYPES if (types == t).any()]
    e = np.array([np.mean(values[types == t]) for t in names], float)
    out = dict(mean=scale * float(e.mean()), types=len(names), by_type={t: scale * float(v) for t, v in zip(names, e)})
    if len(names) < 2:
        return dict(out, bootstrap95=None, t95=None, resolved=False)
    lo, hi = (scale * v for v in CI.cluster_bootstrap_ci(e, n_boot=CFG["boot"], seed=seed, ci_level=0.95)["ci"])
    half = float(stats.t.ppf(0.975, len(e) - 1) * e.std(ddof=1) / math.sqrt(len(e)))
    t = [out["mean"] - scale * half, out["mean"] + scale * half]
    return dict(out, bootstrap95=[lo, hi], t95=t, resolved=bool((lo > 0 and t[0] > 0) or (hi < 0 and t[1] < 0)))


# ================================================================ [METHODS 1] ALine
def agreement(P):
    """Share of equal predicted classes for every pair of models. P: [models, images]."""
    n, out = len(P), np.ones((len(P), len(P)))
    for i in range(n - 1):
        out[i, i + 1:] = out[i + 1:, i] = np.count_nonzero(P[i + 1:] == P[i], axis=1) / P.shape[1]
    return out


_systems = {}


def _system(n, keep):
    """The linear system of ALine-D for the kept pairs: its pseudo-inverse, and which models the pairs determine."""
    key = (n, keep.tobytes())
    if key not in _systems:
        if len(_systems) > 200:
            _systems.clear()
        j, k = (x[keep] for x in np.triu_indices(n, 1))
        A = np.zeros((len(j), n))
        A[np.arange(len(j)), j] = A[np.arange(len(j)), k] = 0.5
        U, s, V = np.linalg.svd(A, full_matrices=False)
        r = int((s > max(A.shape) * np.finfo(float).eps * s[0]).sum())
        U, s, V = U[:, :r], s[:r], V[:r]
        _systems[key] = ((V.T / s) @ U.T, np.linalg.norm(np.eye(n) - V.T @ V, axis=0) <= 1e-9)
    return _systems[key]


def aline(agr_id, agr_ood, acc_id, n_id, limits=None):
    """ALine-S and ALine-D of every model of a set [METHODS 1.2, steps 4 to 9]. agr_*: [n, n] agreements, acc_id: clean accuracies on n_id images.
    An estimate that cannot be used is NaN. limits: keep only pairs whose two agreements lie in this range (check form)."""
    n = len(acc_id)
    x, y = (a[np.triu_indices(n, 1)] for a in (agr_id, agr_ood))
    keep = (x > 0) & (x < 1) & (y > 0) & (y < 1)
    if limits:
        keep &= (x >= limits[0]) & (x <= limits[1]) & (y >= limits[0]) & (y <= limits[1])
    nan = np.full(n, np.nan)
    out = dict(S=nan, D=nan.copy(), a=math.nan, b=math.nan, r2=math.nan, pairs=int(keep.sum()))
    if keep.sum() < 3 or np.ptp(x[keep]) == 0:
        return out
    px, py = ndtri(x[keep]), ndtri(y[keep])
    acc = ndtri(np.clip(acc_id, 0.5 / n_id, 1 - 0.5 / n_id))
    dx = px - px.mean()
    a = float(dx @ (py - py.mean()) / (dx @ dx))
    b = float(py.mean() - a * px.mean())
    if not (math.isfinite(a) and math.isfinite(b)):
        return out
    rest = py - a * px - b
    total = ((py - py.mean())**2).sum()
    j, k = (q[keep] for q in np.triu_indices(n, 1))
    pinv, fixed = _system(n, keep)
    w = pinv @ (py + a * ((acc[j] + acc[k]) / 2 - px))
    out.update(a=a, b=b, r2=float(1 - (rest @ rest) / total) if total > 0 else math.nan, S=ndtr(a * acc + b), D=np.where(fixed, ndtr(w), np.nan))
    return out


def accuracy_line(acc_id, acc_ood, n_id, n_ood):
    """Slope, intercept and R^2 of the accuracy line. It needs labels: a diagnostic, never used to decide."""
    x, y = ndtri(np.clip(acc_id, 0.5 / n_id, 1 - 0.5 / n_id)), ndtri(np.clip(acc_ood, 0.5 / n_ood, 1 - 0.5 / n_ood))
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return dict(slope=math.nan, intercept=math.nan, r2=math.nan)
    q = stats.linregress(x, y)
    return dict(slope=float(q.slope), intercept=float(q.intercept), r2=float(q.rvalue**2))


FORMS = ("main", "filter 0.05-0.98", "H33", "H97", "ALine-S (two lines)", "ALine-S (H33)", "clean-stream variant", "H12")


def job_block(path, model, seed, block, y_held, y_test, clean_streams):
    """One block: all ALine forms for each cell, the diagnostics of the sets, and the monitor score of each condition."""
    st = open_store(path)
    z, f = st.npz(f"outputs/{model}/seed{seed}/{block}.npz"), st.npz(f"frozen/{model}/{block}.npz")
    ck = st.npz(f"models/{model}_checkpoint_pred.npz")["clean_pred"]
    src = st.npz(f"models/{model}_source.npz")
    C, n_id = len(SETTINGS), len(y_held)
    # the 97 models: frozen, then 32 for each candidate
    clean = np.concatenate([ck[-1:], *(z["clean_pred"][:, c] for c in range(3))])
    ood = np.concatenate([f["pred"][None], *(z["block_pred"][:, c] for c in range(3))])
    own = [np.arange(1 + 32 * c, 33 + 32 * c) for c in range(3)]
    id_agr, id_acc = agreement(clean), (clean == y_held).mean(1)
    vc, vo = ck[FROZEN_SET], f["checkpoint_pred"][FROZEN_SET]
    v_agr, v_acc = agreement(vc), (vc == y_held).mean(1)
    partner = None
    if clean_streams:
        p = st.npz(f"extras/clean_streams/{model}/seed{seed}.npz")["clean_pred"]
        partner = [(agreement(p[:, c]), (p[:, c] == y_held).mean(1)) for c in range(3)]
    sub = lambda M, i: M[np.ix_(i, i)]  # noqa: E731
    est = {k: np.full((C, 3, 2), np.nan) for k in FORMS}                # last axis: adapted, frozen
    s_main, line = est["ALine-S (two lines)"], np.full((C, 3, 3), np.nan)
    iid = np.flatnonzero(IID)
    for i in range(C):
        pool = z["pool"][i].astype(int)
        A, V = agreement(ood[:, pool]), agreement(vo[:, pool])
        v, vf = aline(v_agr, V, v_acc, n_id), aline(v_agr, V, v_acc, n_id, (0.05, 0.98))
        whole = aline(id_agr, A, id_acc, n_id)
        for c in range(3):
            o, h33 = own[c], np.concatenate([[0], own[c]])
            q = aline(sub(id_agr, o), sub(A, o), id_acc[o], n_id)
            est["main"][i, c] = q["D"][i], v["D"][-1]
            s_main[i, c], line[i, c] = (q["S"][i], v["S"][-1]), (q["a"], q["b"], q["pairs"])
            est["filter 0.05-0.98"][i, c] = aline(sub(id_agr, o), sub(A, o), id_acc[o], n_id, (0.05, 0.98))["D"][i], vf["D"][-1]
            q = aline(sub(id_agr, h33), sub(A, h33), id_acc[h33], n_id)
            est["H33"][i, c], est["ALine-S (H33)"][i, c] = (q["D"][1 + i], q["D"][0]), (q["S"][1 + i], q["S"][0])
            est["H97"][i, c] = whole["D"][o[i]], whole["D"][0]
            if partner:
                est["clean-stream variant"][i, c] = aline(partner[c][0], sub(A, o), partner[c][1], n_id)["D"][i], v["D"][-1]
            if block.endswith("_s5") and IID[i]:
                est["H12"][i, c] = aline(sub(id_agr, o[iid]), sub(A, o[iid]), id_acc[o[iid]], n_id)["D"][iid.tolist().index(i)], v["D"][-1]
    sets, full = {}, agreement(ood)
    for name, i, ida, idac, oa, oacc in [(c, own[k], sub(id_agr, own[k]), id_acc[own[k]], sub(full, own[k]), (ood[own[k]] == y_test).mean(1)) for k, c in enumerate(CANDS)] + [
            ("frozen", None, v_agr, v_acc, agreement(vo), (vo == y_test).mean(1))]:
        q = aline(ida, oa, idac, n_id)
        sets[name] = dict(slope=q["a"], intercept=q["b"], pairs=q["pairs"], r2_agreement=q["r2"], accuracy_line=accuracy_line(idac, oacc, n_id, len(y_test)))
    pools = z["pool"].astype(int)
    moved = np.array([[(z["fa_pred"][i, c] != z["block_pred"][i, c][pools[i]]).mean() for c in range(3)] for i in range(C)])
    streams = [z["stream"][i][:z["stream_len"][i]].astype(int) for i in range(C)]
    return dict(est=est, line=line, sets=sets, moved=moved, monitor=monitor_scores(src["entropy"], [f["entropy"][s] for s in streams]))


def job_h66(paths, seed, block, y_held):
    """Check set H66: the sets H33 of both source models together. Estimates for the cells of both."""
    Z = [open_store(p).npz(f"outputs/{m}/seed{seed}/{block}.npz") for m, p in paths]
    F = [open_store(p).npz(f"frozen/{m}/{block}.npz")["pred"] for m, p in paths]
    K = [open_store(p).npz(f"models/{m}_checkpoint_pred.npz")["clean_pred"][-1] for m, p in paths]
    if not np.array_equal(Z[0]["pool"], Z[1]["pool"]):
        raise RuntimeError("the two source models do not have the same pools")
    out = np.full((2, len(SETTINGS), 3, 2), np.nan)
    for c in range(3):
        clean = np.concatenate([x for m in (0, 1) for x in (K[m][None], Z[m]["clean_pred"][:, c])])
        ood = np.concatenate([x for m in (0, 1) for x in (F[m][None], Z[m]["block_pred"][:, c])])
        agr, acc = agreement(clean), (clean == y_held).mean(1)
        for i in range(len(SETTINGS)):
            q = aline(agr, agreement(ood[:, Z[0]["pool"][i].astype(int)]), acc, len(y_held))["D"]
            for m in (0, 1):
                out[m, i, c] = q[33 * m + 1 + i], q[33 * m]
    return out


def with_six_rates(groups):
    return (*(CANDS if "rates_other" in groups else ()), *(("poem",) if "rates_poem" in groups else ()))


def job_long(path, model, stream, seed, groups, y_test, y_held):
    """[METHODS 1.5] ALine on one long stream: for each candidate with all six rates (groups: the files that hold the other five) the six models with the six rates; V for the frozen model."""
    st = open_store(path)
    files = [st.npz(f"extras/long_streams/{model}/{stream}_seed{seed}_{g}.npz") for g in ("main", *groups)]
    a = files[0]
    ck, fr = st.npz(f"models/{model}_checkpoint_pred.npz")["clean_pred"][FROZEN_SET], st.npz(f"frozen/{model}/{stream}.npz")["checkpoint_pred"][FROZEN_SET]
    s, y, yc = a["stream"].astype(int), y_test[a["stream"].astype(int)], y_held[a["clean_index"].astype(int)]
    v = aline(agreement(ck), agreement(fr[:, s]), (ck == y_held).mean(1), len(y_held))
    out = dict(frozen=(float(v["D"][-1]), float((fr[-1, s] == y).mean())))
    for c in with_six_rates(groups):
        rows = [(float(q["lr"][i]), q["clean_online_pred"][i], q["online_pred"][i]) for q in files for i in np.flatnonzero(q["method"] == c)]
        rows.sort(key=lambda x: x[0])
        clean, on = np.stack([x[1] for x in rows]), np.stack([x[2] for x in rows])
        q = aline(agreement(clean), agreement(on), (clean == yc).mean(1), len(yc))
        out[c] = [(r[0], float(e), float((o == y).mean())) for r, e, o in zip(rows, q["D"], on)]
    return out


# ================================================================ [METHODS 3.3] POEM's monitor
CLIP, GAMMA = 1.8, 1 / (8 * math.sqrt(3))


def monitor_scores(source, streams):
    """Largest log wealth of the published betting rule on the entropies of the frozen model, for several streams at once.
    F: linear interpolation through (distinct sorted source entropy, share at or below it)."""
    q, n = np.unique(np.asarray(source, float), return_counts=True)
    p = np.cumsum(n) / n.sum()
    L = max(map(len, streams))
    U = np.full((len(streams), L), np.nan)
    for i, z in enumerate(streams):
        U[i, :len(z)] = np.interp(np.asarray(z, float), q, p)
    eps, wealth, best, squares = (np.zeros(len(streams)) for _ in range(4))
    for j in range(L):
        ok = np.isfinite(U[:, j])
        v = np.where(ok, U[:, j] - 0.5, 0.0)
        wealth += np.log1p(eps * v)
        best = np.maximum(best, wealth)
        if j == 0:
            continue                                     # the very first sample makes no update
        g = np.where((eps * v > 0) & (np.abs(eps) > CLIP), 0.0, -v / (1 + eps * v))
        squares += g * g
        move = g != 0
        eps[move] -= GAMMA * g[move] / np.sqrt(squares[move])
    return best


# ================================================================ [B1] thresholds and rules for a score
def suffixes(D, k):
    """The candidates for tau (minus infinity, midpoints of neighbouring scores, plus infinity) from small to large, and for each the
    regret and the number of false ADAPT of 'ADAPT if score >= tau' on these cells."""
    v, at = np.unique(D, return_inverse=True)
    gain, bad = np.bincount(at, k, len(v)), np.bincount(at, k <= 0, len(v))
    mid = (v[:-1] + v[1:]) / 2
    tau = np.concatenate([[-np.inf], np.where(mid > v[:-1], mid, v[1:]), [np.inf]])
    after = lambda x: np.concatenate([np.cumsum(x[::-1])[::-1], [0]])  # noqa: E731
    return tau, np.maximum(k, 0).sum() - after(gain), after(bad)


def thresholds(D, k, B):
    """[B1] tau of the three calibrated rules. Scores that are not finite are left out."""
    ok = np.isfinite(D)
    if not ok.any():
        return dict.fromkeys(RULES, np.inf)
    tau, reg, false = suffixes(D[ok], k[ok])
    return {"cal-regret": float(tau[len(reg) - 1 - int(np.argmin(reg[::-1]))]),
            "cal-few": float(tau[np.flatnonzero(false * FEW.denominator <= FEW.numerator * int(ok.sum()))[0]]),
            "cal-10%": AB.threshold(D, B)}


RULES = ("cal-regret", "cal-few", "cal-10%")
MAIN_A, MAIN_B, FAVOURS = "main, unseen type", "main, types represented", "favours the gate"


def calibrated(D, k, B, folds, cal=None):
    """folds: [(scored cells, calibration cells)]; cal: for each fold the scores of its calibration cells, if they are not D itself."""
    out, taus = {r: np.zeros(len(D), bool) for r in RULES}, {r: [] for r in RULES}
    for j, (te, dv) in enumerate(folds):
        assert not np.intersect1d(te, dv).size
        t = thresholds(D[dv] if cal is None else cal[j], k[dv], B[dv])
        for r in RULES:
            with np.errstate(invalid="ignore"):
                out[r][te] = np.isfinite(D[te]) & (D[te] >= t[r])
            taus[r].append(t[r])
    assert np.array_equal(np.sort(np.concatenate([te for te, _ in folds])), np.arange(len(D)))
    return out, taus


def job_score(d, seed, gates, folds_a, folds_b, folds_g, Da, Db=None, cal_a=None, cal_b=None, native="native", Dg=None, cal_g=None):
    """All rows of one score for one candidate. Da: scores under scheme (a) (or the only score); Db, Dg: under (b) and in the group folds.
    gates: design -> ADAPT decisions of the gate."""
    k, rows = d["k"], {}
    G = {x: decide(k, a) for x, a in gates.items()}

    def add(name, D, adapt, against, taus=None):
        q = decide(k, adapt)
        rows[name] = dict(summary(d, q), cells_not_finite=int((~np.isfinite(D)).sum()), against={g: dict(compare(d, q, G[g], seed), kind=kind) for g, kind in against.items()})
        if taus is not None:
            rows[name].update(thresholds=taus, folds_never_adapt=sum(t == np.inf for t in taus), folds_always_adapt=sum(t == -np.inf for t in taus))
    with np.errstate(invalid="ignore"):
        if native == "native":
            add("native", Da, Da > 0, {"D1": FAVOURS, "D3": "unseen type"})
        elif native:
            add(f"{native} (a)", Da, Da > 0, {"D3": MAIN_A, "D1": FAVOURS})
            add(f"{native} (b)", Db, Db > 0, {"D1": MAIN_B})
    Db, Dg = Da if Db is None else Db, (Da if Db is None else Db) if Dg is None else Dg
    for tag, D, folds, cal, against in (("a", Da, folds_a, cal_a, {"D3": MAIN_A, "D1": FAVOURS}), ("b", Db, folds_b, cal_b, {"D1": MAIN_B}), ("group folds", Dg, folds_g, cal_g, {"D1-group": "sensitivity"})):
        out, taus = calibrated(D, k, d["B"], folds, cal)
        for r in RULES:
            add(f"{r} ({tag})", D, out[r], against, taus[r])
        for g, kind in list(against.items())[:1]:
            add(f"ranking cut ({tag})", D, cut(d, D, gates[g]), {g: kind})
    return rows


# ================================================================ [METHODS 2] MORPHEUS-style
GEOMETRY = ("NC2a", "NC2b", "NC3", "NC4", "NC5")
FORM = {"entropy": ("ENT",), "geometry (appendix)": ("NC1_app", *GEOMETRY), "geometry (text)": ("NC1_text", *GEOMETRY)}
SETS = {"": ("stream", "pool"), ", stream only": ("stream",), ", pool only": ("pool",)}


def forest(X, Y, Xs, seed=0):
    """One forest for each column of Y (one accuracy); predictions for each array of Xs."""
    from sklearn.ensemble import RandomForestRegressor
    out = []
    for y in Y.T:
        m = RandomForestRegressor(n_estimators=CFG["forest"], random_state=seed).fit(X, y)
        out.append([m.predict(x) if len(x) else np.zeros(0) for x in Xs])
    return [np.stack([o[i] for o in out], 1) for i in range(len(Xs))]


def job_forest_a(X, Y, types, t, u, seed=0):
    """Scheme (a), one strength: trained without the types t and u (u = t for the final forests)."""
    keep = (types != t) & (types != u)
    return forest(X[keep], Y[keep], [X[types == t]] + ([X[types == u]] if u != t else []), seed)


def job_forest_b(X, Y, strength, ids, folds):
    """Scheme (b), one candidate: for each fold the predictions of the scored cells, and of the calibration cells by five inner folds
    in the order of _stable_order with salt 'forest-inner'. X, Y: rows of all cells of the candidate."""
    out = []
    for te, dv in folds:
        score, cal = np.full((len(te), Y.shape[1]), np.nan), np.full((len(dv), Y.shape[1]), np.nan)
        order = np.array(_stable_order([ids[i] for i in dv], salt="forest-inner", random_state=0))
        inner = np.empty(len(dv), int)
        inner[order] = np.arange(len(dv)) % 5
        for s in STRENGTHS:
            a, b = strength[te] == s, strength[dv] == s
            score[a] = forest(X[dv[b]], Y[dv[b]], [X[te[a]]])[0]
            for j in range(5):
                f, g = b & (inner != j), b & (inner == j)
                if g.any():
                    cal[g] = forest(X[dv[f]], Y[dv[f]], [X[dv[g]]])[0]
        out.append((score, cal))
    return out


def feature_table(morpheus, order):
    """(stream seed, condition) in the given order -> feature -> values on the stream and on the pool; undefined values become -1."""
    at = {(r["stream_seed"], r["condition"], r["set"]): r for r in morpheus}
    raw = np.array([[[at[s, c, w][k] for k in MORPHEUS_KEYS] for w in ("stream", "pool")] for s, c in order], float)
    return np.where(np.isfinite(raw), raw, -1.0), int((~np.isfinite(raw)).sum())


def columns(F, form, sets):
    return np.concatenate([F[:, ("stream", "pool").index(w)][:, [MORPHEUS_KEYS.index(k) for k in FORM[form]]] for w in sets], 1)


def fit_quality(p, y):
    e, total = p - y, ((y - y.mean())**2).sum()
    return dict(r2=float(1 - (e @ e) / total) if total > 0 else None, mean_absolute_error_pp=100 * float(np.abs(e).mean()), root_mean_squared_error_pp=100 * float(math.sqrt((e @ e) / len(e))))


def morpheus_predictions(P, F, folds, group_folds, pool):
    """P: panels of the three candidates in the same order of cells. For each form the predicted accuracies [cells, frozen + 3]:
    (a), the nested predictions for its calibration, (b) and the group folds; and the forms of the second table."""
    d = P["tent"]
    Y = np.stack([d["a0"], *(P[c]["aa"] for c in CANDS)], 1)
    strength, typ, types = np.array([c.split("|")[4] for c in d["cond"]]), d["type"], types_of(d)
    jobs, where = [], []
    for form in FORM:
        for tag, sets in SETS.items():
            X = columns(F, form, sets)
            for s in STRENGTHS:
                i = np.flatnonzero(strength == s)
                for a, t in enumerate(types):
                    for u in [t] + (types[:a] if not tag else []):
                        jobs.append((ME, "job_forest_a", X[i], Y[i], typ[i], t, u))
                        where.append((form + tag, "a", i, t, u, 0))
                    for r in range(1, 5) if not tag else ():
                        jobs.append((ME, "job_forest_a", X[i], Y[i], typ[i], t, t, r))
                        where.append((form, "a", i, t, t, r))
            if not tag:
                for c in CANDS:
                    for kind, ff in (("b", folds[c]), ("g", group_folds[c])):
                        for j in range(0, len(ff), 5):
                            jobs.append((ME, "job_forest_b", X, np.stack([Y[:, 0], P[c]["aa"]], 1), strength, P[c]["ids"].tolist(), ff[j:j + 5]))
                            where.append((form, kind, c, j))
    out = {}
    for w, q in zip(where, pool.map(jobs), strict=True):
        o = out.setdefault(w[0], dict(a=np.full((5, len(typ), 4), np.nan), nested=np.full((len(typ), len(types), 4), np.nan), b={c: [] for c in CANDS}, g={c: [] for c in CANDS}))
        if w[1] == "a":
            _, _, i, t, u, r = w
            if t == u:
                o["a"][r, i[typ[i] == t]] = q[0]
            else:                                        # a forest without t and u serves both: t scored and u calibrating, and the other way round
                o["nested"][i[typ[i] == t], types.index(u)], o["nested"][i[typ[i] == u], types.index(t)] = q
        else:
            o[w[1]][w[2]] += q
    return out, Y


# ================================================================ [B3] choosing among actions
def choose(d, chosen, K, seed):
    """chosen: index of the action for each row; K: correct images [rows, actions], action 0 = frozen."""
    n = np.arange(len(chosen))
    best, got = K.max(1), K[n, chosen]
    return dict(regret_pp=type_interval(d["type"], (best - got).astype(float), seed, 100 / d["images"]), best_choice_pct=100 * float((got == best).mean()),
                harmed=int(((chosen != 0) & (got <= K[:, 0])).sum()), change_pp=type_interval(d["type"], (got - K[:, 0]).astype(float), seed, 100 / d["images"]),
                chosen=np.bincount(chosen, minlength=K.shape[1]).tolist(), rows=len(chosen))


def best_on_average(types, K):
    """The action with the highest mean accuracy on the other types."""
    out = np.zeros(len(types), int)
    for t in set(types.tolist()):
        out[types == t] = int(np.argmax(K[types != t].sum(0)))
    return out


# ================================================================ one model: everything on the grid
def rows_by_seed(d):
    return [(int(s), c) for s, c in zip(d["seed"], d["cond"].tolist())]


def score_folds(d, raw):
    """Scheme (a), scheme (b) = the folds of the gate (cells without finite features by position modulo 5), and the group folds
    (such cells stand with their repeat, or by position if the repeat is not finite either)."""
    a = [(np.flatnonzero(d["type"] == t), np.flatnonzero(d["type"] != t)) for t in types_of(d)]
    b = [(np.flatnonzero(te), np.flatnonzero(dv)) for te, dv in AB.kga_folds(d, raw["hashes"])]
    g, odd = [], {s: np.flatnonzero((d["seed"] == s) & ~d["finite"]) for s in set(d["seed"].tolist())}
    for j, f in enumerate(raw["group_folds"]):
        s = int(d["seed"][f["score"][0]])
        fin = np.flatnonzero((d["seed"] == s) & d["finite"])
        own = set(d["group"][f["score"]].tolist())
        elsewhere = set(d["group"][np.setdiff1d(fin, f["score"])].tolist())         # a cell without finite features goes where its repeat is scored
        extra = [i for n, i in enumerate(odd[s]) if d["group"][i] in own or (d["group"][i] not in elsewhere and n % 5 == j % 5)]
        g.append((np.sort(np.concatenate([f["score"], np.array(extra, int)])), np.setdiff1d(fin, f["score"])))
    return a, b, g


def estimator_scores(d, estimates, cand):
    at = {(r["stream_seed"], r["condition"], r["method"]): r for r in estimates}
    out = {}
    for key in PUB.KEYS:
        with np.errstate(invalid="ignore"):
            D = np.array([at[s, c, cand][key] - at[s, c, "frozen"][key] for s, c in rows_by_seed(d)], float)
        out[key] = np.where(np.isfinite(D), D, np.nan)
    return out


ALINE_MAIN = "TTA/ALine-style (ALine-D formula, our model sets)"
MONITOR = "POEM-monitor-style"
H66 = "TTA/ALine-style, set H66 (both architectures)"
SECOND = {"H33": "TTA/ALine-style, set H33", "H97": "TTA/ALine-style, set H97", "filter 0.05-0.98": "TTA/ALine-style, pair filter 0.05 to 0.98",
          "clean-stream variant": "clean-stream variant (ours)", "ALine-S (two lines)": "ALine-S-style, two lines (H32 and V)", "ALine-S (H33)": "ALine-S-style, one set H33 (compares clean accuracy)"}
FIVE_NAMES = {"ac": "Average confidence", "doc": "Difference of confidences", "atc_mc": "ATC, confidence", "atc_ne": "ATC, entropy", "cot": "COT", "nuc": "Nuclear norm", "aetta": "AETTA"}


def estimator_label(key):
    for tail, words in (("_ts", ", fitted temperature"), ("_t04", ", temperature 0.4")):
        if key.endswith(tail):
            return FIVE_NAMES[key[:-len(tail)]] + words
    return FIVE_NAMES[key]


def analyse_methods(data, model, P, raw, pool):
    """P: panels of the model by candidate; raw: decisions of the gate from Part A."""
    path, seeds = data.predictions[model], data.seeds[model]
    jobs = [(ME, "job_block", path, model, s, b, data.y_held, data.y_test, "R3" in data.extras) for s in seeds for b in BLOCK_NAMES]
    blocks = pool.map(jobs)                              # stream seed, then block: the order of the panel
    n = len(seeds) * len(BLOCK_NAMES) * len(SETTINGS)
    stack = lambda f: np.concatenate([f(q) for q in blocks])  # noqa: E731
    EST = {k: stack(lambda q, k=k: q["est"][k]) for k in FORMS}
    s_main, line, moved, monitor = EST["ALine-S (two lines)"], stack(lambda q: q["line"]), stack(lambda q: q["moved"]), stack(lambda q: q["monitor"])
    jobs, where, out = [], [], dict(main={c: {} for c in CANDS}, second={c: {} for c in CANDS})
    folds, group_folds = {}, {}
    for c in CANDS:
        assert len(P[c]["k"]) == n and P[c]["cond"].tolist() == P["tent"]["cond"].tolist()
        fa, folds[c], group_folds[c] = score_folds(P[c], raw[c])
    F, undefined = feature_table(data.morpheus[model], rows_by_seed(P["tent"]))
    M, Y = morpheus_predictions(P, F, folds, group_folds, pool)
    small = lambda d: {k: d[k] for k in ("k", "B", "type", "seed")}  # noqa: E731
    for j, c in enumerate(CANDS):
        d = P[c]
        fa, fb, fg = score_folds(d, raw[c])
        gates = {x: act(*raw[c][x])[0] for x in ("D1", "D3", "D1-group")}
        base = (small(d), BOOT_SEED[c], gates, fa, fb, fg)
        add = lambda table, name, *a, **kw: (jobs.append((ME, "job_score", *base, *a)), where.append((table, c, name)))  # noqa: E731,B023
        add("main", ALINE_MAIN, EST["main"][:, j, 0] - EST["main"][:, j, 1])
        for form, name in SECOND.items():
            if form in EST and np.isfinite(EST[form]).any():
                add("second", name, EST[form][:, j, 0] - EST[form][:, j, 1])
        add("main", MONITOR, monitor)
        for key, D in estimator_scores(d, data.estimates[model], c).items():
            if key == "aetta" and data.aetta_seeds[model] != list(seeds):
                continue                                 # not run, or not for every analysed stream seed (then: aetta_part)
            add("main" if key in PUB.PRIMARY else "second", estimator_label(key), D)
        for form in FORM:
            q = M[form]
            diff = lambda x: x[..., -1] - x[..., 0]  # noqa: E731  (adapted minus frozen)
            Da = q["a"][0][:, j + 1] - q["a"][0][:, 0]
            cal_a = [q["nested"][dv, a, j + 1] - q["nested"][dv, a, 0] for a, (_, dv) in enumerate(fa)]
            D2 = {}
            for kind, ff in (("b", fb), ("g", fg)):
                v = np.full(n, np.nan)
                for (te, _), (score, _) in zip(ff, q[kind][c], strict=True):
                    v[te] = diff(score)
                D2[kind] = v, [diff(cal) for _, cal in q[kind][c]]
            add("main", f"MORPHEUS-style, {form}", Da, D2["b"][0], cal_a, D2["b"][1], "larger prediction wins", D2["g"][0], D2["g"][1])
    for (table, c, name), rows in zip(where, pool.map(jobs), strict=True):
        if name == MONITOR:                              # its own rule is an alarm: wealth of 100 or more
            d, q = P[c], decide(P[c]["k"], monitor >= math.log(100))
            gate = {x: decide(d["k"], act(*raw[c][x])[0]) for x in ("D1", "D3")}
            rows["native"].update(summary(d, q), against={g: dict(compare(d, q, gate[g], BOOT_SEED[c]), kind=kind) for g, kind in (("D1", FAVOURS), ("D3", "unseen type"))})
        out[table][c][name] = rows
    for c in CANDS:
        d = P[c]
        out["main"][c] = dict(sorted(out["main"][c].items(), key=lambda q: 0 if q[0] == ALINE_MAIN else 1 if q[0].startswith("MORPHEUS") else 2 if q[0] == MONITOR else 4 if q[0] == "AETTA" else 3))
        g3 = decide(d["k"], act(*raw[c]["D3"])[0])
        out.setdefault("morpheus_second", {})[c] = morpheus_second(d, M, CANDS.index(c), g3, act(*raw[c]["D3"])[0])
    out["morpheus_quality"] = {form + tag: {w: fit_quality(M[form + tag]["a"][0][:, i], Y[:, i]) for i, w in enumerate(("frozen", *CANDS))} for form in FORM for tag in SETS}
    out["morpheus_undefined_values"] = undefined
    out["aline_iid_severity_5"] = aline_iid(P, EST)
    out["aline_diagnostics"] = aline_diagnostics(P, EST, s_main, line, moved, blocks)
    out["choice_of_one_of_four"] = choice_table(P, M, raw)
    out["counts"] = {t: count_verdicts(out[t]) for t in ("main", "second")}
    if data.aetta_seeds[model] and data.aetta_seeds[model] != list(seeds):
        out["aetta_part"] = dict(stream_seeds=data.aetta_seeds[model], rows=aetta_part(data, model, P, raw, pool))
    return out


def restrict(d, raw, seeds):
    """The panel and the decisions of the gate for some of the stream seeds; the folds are renumbered."""
    every, keep = sorted(set(d["seed"].tolist())), np.isin(d["seed"], seeds)
    new = np.cumsum(keep) - 1
    fold = lambda ff: [dict(score=new[f["score"]], cal=new[f["cal"]]) for f in ff if keep[f["score"][0]]]  # noqa: E731
    return take(d, keep), dict({x: raw[x][..., keep] for x in ("D1", "D3", "D1-group")}, folds=fold(raw["folds"]), group_folds=fold(raw["group_folds"]),
                               hashes=[h for s, i in zip(every, range(0, 5 * len(every), 5)) if s in seeds for h in raw["hashes"][i:i + 5]])


def aetta_part(data, model, P, raw, pool):
    """AETTA where it is complete for some of the analysed stream seeds only: the same rows, the gate on the same stream seeds."""
    jobs = []
    for c in CANDS:
        d, q = restrict(P[c], raw[c], data.aetta_seeds[model])
        jobs.append((ME, "job_score", {k: d[k] for k in ("k", "B", "type", "seed")}, BOOT_SEED[c], {x: act(*q[x])[0] for x in ("D1", "D3", "D1-group")}, *score_folds(d, q), estimator_scores(d, data.estimates[model], c)["aetta"]))
    return {c: {"AETTA": rows} for c, rows in zip(CANDS, pool.map(jobs), strict=True)}


def h66_rows(data, panels, raws, seeds, pool):
    """[B2] The set of both architectures, for the stream seeds that are complete for both models."""
    paths, out, jobs, where = [(m, data.predictions[m]) for m in data.models], {m: {} for m in data.models}, [], []
    E = np.concatenate(pool.map([(ME, "job_h66", paths, s, b, data.y_held) for s in seeds for b in BLOCK_NAMES]), 1)
    for i, m in enumerate(data.models):
        for j, c in enumerate(CANDS):
            d, raw = restrict(panels[m][c], raws[m][c], seeds)
            jobs.append((ME, "job_score", {k: d[k] for k in ("k", "B", "type", "seed")}, BOOT_SEED[c], {x: act(*raw[x])[0] for x in ("D1", "D3", "D1-group")}, *score_folds(d, raw), E[i, :, j, 0] - E[i, :, j, 1]))
            where.append((m, c))
    for (m, c), rows in zip(where, pool.map(jobs), strict=True):
        out[m][c] = {H66: rows}
    return out


def morpheus_second(d, M, j, gate, gate_adapt):
    """[B2, second table] Stream only and pool only, by their own rule and by the ranking cut; and the spread over the forest seeds 0 to 4."""
    out = {}
    for form in FORM:
        for tag in list(SETS)[1:]:
            D = M[form + tag]["a"][0][:, j + 1] - M[form + tag]["a"][0][:, 0]
            out[f"MORPHEUS-style, {form}{tag}"] = {n: dict(summary(d, q), against={"D3": compare(d, q, gate, BOOT_SEED[CANDS[j]])}) for n, q in (("larger prediction wins (a)", decide(d["k"], D > 0)), ("ranking cut (a)", decide(d["k"], cut(d, D, gate_adapt))))}
        v = [summary(d, decide(d["k"], q[:, j + 1] > q[:, 0])) for q in M[form]["a"]]
        out[f"MORPHEUS-style, {form}, forest seeds 0 to 4"] = {k: [min(x[k] for x in v), max(x[k] for x in v)] for k in ("adapt", "false_adapt", "regret_pp")}
    return out


def aline_iid(P, EST):
    """[B5.4] iid cells of severity 5: native rule of the set H12 (12 iid models) beside the main form and always adapt."""
    out, d0 = {}, P["tent"]
    use = np.array(["|s5|" in c and "|iid|" in c for c in d0["cond"].tolist()])
    for j, c in enumerate(CANDS):
        d = {k: P[c][k][use] for k in ("k", "type", "seed", "aa", "a0", "B")}
        rows = {}
        for name, form in (("set H12", "H12"), ("set H32", "main")):
            e = EST[form][use][:, j]
            D = e[:, 0] - e[:, 1]
            with np.errstate(invalid="ignore"):
                rows[name] = dict(summary(d, decide(d["k"], D > 0)), cells_not_finite=int((~np.isfinite(D)).sum()), mean_absolute_error_pp=mean_error(e[:, 0], d["aa"]), mean_absolute_error_frozen_pp=mean_error(e[:, 1], d["a0"]), right_sign_pct=right_sign(D, d["k"]))
        rows["always adapt"] = summary(d, decide(d["k"], np.ones(len(d["k"]), bool)))
        out[c] = rows
    return out


def mean_error(e, a):
    ok = np.isfinite(e)
    return 100 * float(np.abs(e[ok] - a[ok]).mean()) if ok.any() else None


def right_sign(D, k):
    """Share of cells in which the score has the sign of the benefit; a score that is not finite is wrong."""
    return 100 * float((np.isfinite(D) & (np.sign(np.nan_to_num(D)) == np.sign(k))).mean())


def aline_diagnostics(P, EST, s_main, line, moved, blocks):
    """[METHODS 1.2] By severity and candidate, and for V. Reported, never used to decide."""
    sev, out = np.array([c.split("|")[1] for c in P["tent"]["cond"].tolist()]), {}
    for s in SEVERITIES:
        m, sets = sev == f"s{s}", [q["sets"] for i, q in enumerate(blocks) if BLOCK_NAMES[i % len(BLOCK_NAMES)].endswith(f"_s{s}")]
        for j, c in enumerate((*CANDS, "frozen")):
            v = [q[c] for q in sets]
            r2, r2_acc = np.array([x["r2_agreement"] for x in v]), np.array([x["accuracy_line"]["r2"] for x in v])
            row = dict(sets=len(v), slope=nanmean([x["slope"] for x in v]), intercept=nanmean([x["intercept"] for x in v]), pairs=nanmean([x["pairs"] for x in v]), r2_agreement=nanmean(r2), r2_accuracy=nanmean(r2_acc),
                       accuracy_slope=nanmean([x["accuracy_line"]["slope"] for x in v]), accuracy_intercept=nanmean([x["accuracy_line"]["intercept"] for x in v]),
                       sets_strong_line_pct=100 * float((r2 >= 0.95).mean()), sets_weak_line_pct=100 * float((~(r2 > 0.75)).mean()))
            if c != "frozen":
                e, d = EST["main"][m, j], P[c]
                row.update(mean_absolute_error_D_pp=mean_error(e[:, 0], d["aa"][m]), mean_absolute_error_S_pp=mean_error(s_main[m, j, 0], d["aa"][m]), right_sign_pct=right_sign(e[:, 0] - e[:, 1], d["k"][m]),
                           cells_not_finite=int((~np.isfinite(e).all(1)).sum()), mean_slope_on_the_pools=nanmean(line[m, j, 0]), predictions_changed_by_the_blocks_pct=100 * float(moved[m, j].mean()))
            else:
                row.update(mean_absolute_error_D_pp=mean_error(EST["main"][m, 0, 1], P["tent"]["a0"][m]), mean_absolute_error_S_pp=mean_error(s_main[m, 0, 1], P["tent"]["a0"][m]))
            out[f"severity {s}, {c}"] = row
    return out


def nanmean(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else None


def choice_table(P, M, raw):
    """[B3] One of four: frozen, Tent, EATA, SAR."""
    K = np.stack([np.rint(N_POOL * P["tent"]["a0"]).astype(int)] + [np.rint(N_POOL * P["tent"]["a0"]).astype(int) + P[c]["k"] for c in CANDS], 1)
    d, seed = dict(type=P["tent"]["type"], images=N_POOL), BOOT_SEED["condition"]
    p = np.nan_to_num(np.stack([raw[c]["D3"][0] for c in CANDS], 1), nan=-np.inf)
    rows = {f"MORPHEUS-style, {f}": np.argmax(M[f]["a"][0], 1) for f in FORM}
    rows["largest point prediction of the regressor of the gate, if above zero (ours; not the gate)"] = np.where(p.max(1) > 0, 1 + p.argmax(1), 0)
    rows["best on average on the other types"] = best_on_average(d["type"], K)
    rows.update({f"always {NAME[a].lower() if a == 'frozen' else NAME[a]}": np.full(len(K), i) for i, a in enumerate(("frozen", *CANDS))})
    return {n: choose(d, np.asarray(c), K, seed) for n, c in rows.items()}


def count_verdicts(table):
    """[D] For each kind of comparison: how many favour the gate, the other rule, neither, or both."""
    out = {}
    for by in table.values():
        for rows in by.values():
            for r in rows.values():
                for g, q in r["against"].items():
                    v = out.setdefault(f"{q['kind']} (gate {g})", {})
                    v[q["verdict"]] = v.get(q["verdict"], 0) + 1
    return out


# ================================================================ [B4] POEM as an adapter
def change_row(d, change, adapted, seed, images=N_POOL):
    """Mean accuracy change against the frozen model and number of harmed conditions."""
    return dict(change_pp=type_interval(d["type"], change.astype(float), seed, 100 / images), harmed=int((adapted & (change <= 0)).sum()), adapted=int(adapted.sum()), conditions=len(change))


def poem_grid(records, seeds, P, raw, pool):
    """One pass on the grid: the rows of B4, for all conditions and for those with and without a step. seeds: those with complete POEM
    jobs; the rows of the other candidates and of the gate use the same stream seeds."""
    P, raw = (dict(zip(CANDS, x)) for x in zip(*(restrict(P[c], raw[c], seeds) for c in CANDS)))
    d = panel(records, "poem", seeds)
    q = fit_designs({"poem": d}, pool, what=("D1", "D3"))["poem"]
    seed, one, zero = BOOT_SEED["condition"], np.ones(len(d["k"]), bool), np.zeros(len(d["k"]), int)
    rows = {"always freeze": (zero, ~one)}
    for c in CANDS:
        a = act(*raw[c]["D1"])[0]
        rows[f"always {NAME[c]}"], rows[f"gate on {NAME[c]}"] = (P[c]["k"], one), (P[c]["k"] * a, a)
    a = act(*q["D1"])[0]
    rows["always POEM"], rows["gate fitted on the POEM cells"] = (d["k"], one), (d["k"] * a, a)
    steps = {(r["stream_seed"], r["condition"]): r["poem"]["steps"] for r in records if r["method"] == "poem"}
    step = np.array([steps[k] > 0 for k in rows_by_seed(d)])
    out = dict(stream_seeds=list(seeds), conditions_without_a_step=int((~step).sum()), conditions=len(step), gate_on_poem={x: measure(d, *q[x], BOOT_SEED["poem"]) for x in ("D1", "D3")})
    for name, m in (("all conditions", one), ("conditions with a step", step), ("conditions without a step", ~step)):
        out[name] = {n: change_row({"type": d["type"][m]}, k[m], ad[m], seed) for n, (k, ad) in rows.items()} if m.any() else None
    large = np.array(["|large_iid|" in c for c in d["cond"].tolist()])
    out["without_a_step_with_batch_200"] = int((large & ~step).sum())
    basic = panel(records, "poem_basic", seeds)
    e = {"type": d["type"][large]}
    assert basic["cond"].tolist() == d["cond"][large].tolist()
    out["batch 200: full and basic loss"] = {"POEM, full loss": change_row(e, d["k"][large], one[large], seed), "POEM, basic loss": change_row(e, basic["k"], one[large], seed)}
    return out


def replay(rows, d_seeds, P, raw):
    d, seed = panel(rows, "poem_replay", d_seeds), BOOT_SEED["condition"]
    use = np.isin(P["tent"]["seed"], d_seeds)
    one = np.ones(len(d["k"]), bool)
    out = {"always POEM-style, replayed": change_row(d, d["k"], one, seed)}
    for c in CANDS:
        out[f"always {NAME[c]}"] = change_row(d, P[c]["k"][use], one, seed)
        a = act(*raw[c]["D1"])[0][use]
        out[f"gate on {NAME[c]}"] = change_row(d, P[c]["k"][use] * a, a, seed)
    return out


# ================================================================ [B4, B5] long streams
def long_table(rows, keys):
    """rows of one kind of stream. keys: the runs (method, rate) in order."""
    out, seed = {}, BOOT_SEED["condition"]
    for m, lr in keys:
        r = [x for x in rows if x["method"] == m and x["lr"] == lr]
        if not r:
            continue
        d = {"type": np.array([x["type"] for x in r])}
        on, pool = np.array([x["online_ka"] - x["online_k0"] for x in r]), np.array([x["ka"] - x["k0"] for x in r])
        clean = r[0]["type"] == "clean"
        v = {}
        for name, k, images in (("online", on, 8000), ("pool", pool, N_POOL)):
            v[name] = (dict(change_pp=dict(mean=100 * float(k.mean()) / images, range=[100 * float(k.min()) / images, 100 * float(k.max()) / images]), harmed=int((k <= 0).sum()), conditions=len(k)) if clean
                       else change_row(d, k, np.ones(len(k), bool), seed, images))
        out[f"{NAME[m]}" + ("" if lr is None else f", rate {lr:g}")] = v
    return out


def long_streams(data, model, pool):
    R, out = data.results, {}
    read = lambda group, seeds: [r for s in seeds for t, v in LONG for r in R.lines(f"extras/long_streams/{model}/{t}_s{v}_seed{s}_{group}.jsonl")]  # noqa: E731
    every, main_keys = (0, 1, 2, 3, 4), [(m, None if m == "bn" else 0.001) for m in MAIN_RUNS]
    kinds = {f"severity {s}": (lambda r, s=s: r["severity"] == s) for s in SEVERITIES} | {"clean streams": lambda r: r["severity"] == 0}
    main = read("main", every)
    out["main"] = {k: long_table([r for r in main if f(r)], main_keys) for k, f in kinds.items()}
    out["morpheus"] = long_morpheus(data, model, main, pool)
    groups = [g for p, g in (("R5p", "rates_poem"), ("R5x", "rates_other")) if p in data.extras]
    for g, runs in (("rates_poem", MAIN_RUNS[:2]), ("rates_other", MAIN_RUNS[2:5])):
        if g in groups:                                  # all six rates in one table; none is picked
            rates, keys = main + read(g, every), [(m, r) for m in runs for r in sorted((*RATES, 0.001))]
            out[g] = {k: long_table([r for r in rates if f(r)], keys) for k, f in kinds.items()}
    if "rates_other" in groups:
        out["batches of 4"] = {k: long_table([r for r in read("batch4", (0,)) if f(r)], main_keys) for k, f in kinds.items()}
    if groups:
        jobs = [(ME, "job_long", data.predictions[model], model, f"{t}_s{v}", s, groups, data.y_test, data.y_held) for s in every for t, v in LONG if t != "clean"]
        out["aline"] = long_aline(jobs, pool.map(jobs))
    return out


def long_aline(jobs, results):
    """[B5.2] Mean absolute error of ALine-D for the online accuracy, and the share of right signs of the estimated gain, by severity, candidate and rate."""
    cells = {}
    for j, q in zip(jobs, results, strict=True):
        e0, a0 = q["frozen"]
        for c in with_six_rates(j[6]):
            for lr, e, a in q[c]:
                cells.setdefault((j[4][-1], c, lr), []).append((e, a, e0, a0))
    out = {}
    for (s, c, lr), v in sorted(cells.items(), key=lambda q: (q[0][0] != "5", NUMBER.get(q[0][1], (*CANDS, "poem").index(q[0][1])), q[0][2])):
        e, a, e0, a0 = np.array(v, float).T
        gain = np.rint(8000 * (a - a0))
        out[f"severity {s}, {NAME[c]}, rate {lr:g}"] = dict(streams=len(v), mean_absolute_error_pp=mean_error(e, a), mean_absolute_error_frozen_pp=mean_error(e0, a0), right_sign_pct=right_sign(e - e0, gain),
                                                              estimates_not_finite=int((~np.isfinite(e - e0)).sum()), streams_where_adapting_helps=int((gain > 0).sum()))
    return out


ACTIONS = ("frozen", "bn", "tent", "eata", "sar", "poem")


def long_morpheus(data, model, main, pool):
    """[B5.3] Severity 5: features of the frozen model on the 8,000 stream images; forests from the 14 other types."""
    s5 = [r for r in main if r["severity"] == 5]
    keys = [(s, t) for s in (0, 1, 2, 3, 4) for t in TYPES]
    at = {(r["stream_seed"], r["type"], r["method"]): r for r in s5}
    K = np.array([[at[s, t, "bn"]["online_k0"]] + [at[s, t, a]["online_ka"] for a in ACTIONS[1:]] for s, t in keys])
    f = [data.results.lines(f"extras/long_streams/{model}/{t}_s5_seed{s}_morpheus.jsonl")[0] for s, t in keys]
    raw = np.array([[r[k] for k in MORPHEUS_KEYS] for r in f], float)
    F, types = np.where(np.isfinite(raw), raw, -1.0), np.array([t for _, t in keys])
    d, seed, rows, quality = dict(type=types, images=8000), BOOT_SEED["condition"], {}, {}
    jobs = [(ME, "job_forest_a", F[:, [MORPHEUS_KEYS.index(k) for k in FORM[form]]], K / 8000, types, t, t) for form in FORM for t in TYPES]
    done = pool.map(jobs)
    for i, form in enumerate(FORM):
        p = np.full(K.shape, np.nan)
        for t, q in zip(TYPES, done[i * len(TYPES):], strict=False):
            p[types == t] = q[0]
        rows[f"MORPHEUS-style, {form}"] = choose(d, p.argmax(1), K, seed)
        quality[form] = {a: fit_quality(p[:, j], K[:, j] / 8000) for j, a in enumerate(ACTIONS)}
    rows["best on average on the other types"] = choose(d, best_on_average(types, K), K, seed)
    rows.update({f"always {NAME[a]}": choose(d, np.full(len(K), j), K, seed) for j, a in enumerate(ACTIONS)})
    return dict(actions=list(ACTIONS), rows=rows, quality=quality)


def clean_stream_table(data, model):
    """[B2] R3 as a plain description: what adapting does when there is no shift. The gate is not applied."""
    rows = [r for s in (0, 1, 2, 3, 4) for r in data.results.lines(f"extras/clean_streams/{model}/seed{s}.jsonl")]
    out = {}
    for c in CANDS:
        for strength in STRENGTHS:
            k = np.array([r["ka"] - r["k0"] for r in rows if r["method"] == c and f"|{strength}|" in r["condition"]])
            out[f"{NAME[c]}, {strength}"] = dict(settings=len(k), mean_change_pp=points(k.sum(), len(k)), range_pp=[100 * float(k.min()) / N_POOL, 100 * float(k.max()) / N_POOL], harmed=int((k <= 0).sum()))
    return out


assert Fraction(FEW) == Fraction(1, 400) and K_CLASSES == 100 and take
