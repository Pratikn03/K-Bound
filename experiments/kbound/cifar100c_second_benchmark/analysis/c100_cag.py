"""Part C of PLAN.md: the deploy-or-keep rule CAG-Nest (METHODS.md, section 4; reading note zheng.md). Our own implementation.

A domain is one condition; its batch is the pool of 2,000 images. A flip is an image whose predicted class the update changes; its outcome
h is +1 (correction), 0 or -1 (error). Forms: W1 and W2 decide on one candidate (whole update); P and P-reg make one decision for each
condition among Tent, EATA and SAR and may keep single predictions.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
from c100_base import BATCH, BLOCK_NAMES, BOOT_SEED, CANDS, CFG, N_POOL, NAME, compare, decide, summary, types_of
from c100_data import open_store
from c100_gate import act, division
from c100_methods import type_interval

ME = "c100_cag"
GAMMAS = np.geomspace(0.05, 50, 30)
ONE = int(np.argmin(np.abs(GAMMAS - 1)))                 # "Gamma = 1" is the grid value nearest to 1: 1.106
THRESHOLDS = np.linspace(-0.05, 0.25, 30)                # P-reg
SHRINK, PRIOR, HIGH, OVERUSED = 10, 16, 0.9, 1.5
CUTS, CREDITS, DEFAULT = (-0.2, -0.1, 0.0), (0.0, 0.25, 0.5, 0.75, 1.0), (-0.1, 0.5)
SPLITS = (0, 1)


def low(gamma, p):
    """Smallest mean outcome of a flip under the sensitivity model. gamma: [g]; p: [flips, 3] = probabilities of -1, 0, +1. Returns [g, flips]."""
    g = np.atleast_1d(gamma)[:, None]
    minus, zero, plus = p.T
    num = plus / g - g * minus
    return num / (plus / g + g * minus + np.where(num < 0, 1 / g, g) * zero)


def rank_index(scores):
    """[METHODS 4.2] scores: for each calibration domain the index of the largest grid value with a harmful deployment, -1 if there is
    none. Returns the index of the grid value for new domains, or None: keep the frozen model."""
    n = len(scores)
    k = -(-9 * (n + 1) // 10)
    if k > n:
        return None
    i = int(np.sort(scores)[k - 1]) + 1
    return i if i < len(GAMMAS) else None


def harm_scores(deploy, gain):
    """deploy, gain: [grid values, domains]. A gain of zero counts as harm."""
    bad = deploy & (gain <= 0)
    return np.where(bad.any(0), len(bad) - 1 - np.argmax(bad[::-1], 0), -1)


# ================================================================ data and features
def write_table(data, model, folder):
    """The stored classes and confidences of all analysed conditions of a model as arrays on disk, for the worker processes."""
    st, parts = open_store(data.predictions[model]), {k: [] for k in ("y", "f0_pred", "f0_conf", "fa_pred", "fa_conf")}
    for s in data.seeds[model]:
        for b in BLOCK_NAMES:
            z = st.npz(f"outputs/{model}/seed{s}/{b}.npz")
            for k, v in parts.items():
                v.append(z[k][:, :3] if k.startswith("fa") else z[k])
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for k, v in parts.items():
        paths[k] = str(folder / f"{model}_{k}.npy")
        np.save(paths[k], np.concatenate(v)[..., :CFG["cag_images"]])          # all 2,000; fewer in a fast rehearsal only
    return paths


def entropy_of_histogram(counts):
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log(p)).sum())


class Flips:
    """The flips of some domains and updates. X: the columns that need no reference domains. kind: 'P' (menu of three), 'W1' or 'W2'
    (one update; W2 uses the two others as evidence)."""

    def __init__(self, paths, domains, batch, kind, menu):
        T = {k: np.load(p, mmap_mode="r") for k, p in paths.items()}
        self.kind, self.menu = kind, list(menu)
        got = {k: [] for k in ("X", "dom", "up", "old", "new", "stratum", "h")}
        self.gain = np.zeros((len(domains), len(menu)), int)     # benefit of every whole update, in images
        for i, q in enumerate(domains):
            y, p0, c0, P, C = (np.asarray(T[k][q]) for k in ("y", "f0_pred", "f0_conf", "fa_pred", "fa_conf"))
            n0 = np.bincount(p0, minlength=256)
            for u, a in enumerate(self.menu):
                pa, ca = P[a], C[a]
                f = np.flatnonzero(pa != p0)
                self.gain[i, u] = (pa == y).sum() - (p0 == y).sum()
                new, old, na, m = pa[f], p0[f], np.bincount(pa, minlength=256), len(p0)
                others = [b for b in range(len(P)) if b != a]
                with np.errstate(invalid="ignore"):
                    high, high0 = ca > HIGH, c0 > HIGH
                votes = np.stack([P[b][f] == new for b in others])
                stay = np.stack([P[b][f] == old for b in others])
                ratio = (na[new] + 1) / (n0[new] + 1)
                e0, ea, m0, ma = entropy_of_histogram(n0), entropy_of_histogram(na), float(c0.mean()), float(ca.mean())
                agree = votes.mean(0)
                point = [ca[f], c0[f], np.log(ratio), ratio > OVERUSED]
                domain = [len(f) / m, m0, ma, ma - m0, high.mean() - high0.mean(), e0, ea, ea - e0, math.log2(batch[i])]
                share = [na[new] / m, n0[new] / m, na[old] / m, n0[old] / m]
                if kind != "W1":
                    point, domain = [agree, *point], [*domain, agree.mean() if len(f) else 0.0]
                cols = point + domain + (share if kind == "W1" else [np.full(len(f), v == u) for v in range(len(menu))][:len(menu) if kind == "P" else 0]
                                         + [x for v, w in zip(votes, stay) for x in (v, w)] + [stay.mean(0)] + share)
                self.small = len(point) + len(domain)            # "point" and "domain" columns: all that CAG-blend uses
                got["X"].append(np.stack([np.broadcast_to(np.asarray(c, np.float32), len(f)) for c in cols], 1))
                got["stratum"].append(high[f] + 2 * (0 if kind == "W1" else votes.sum(0)))
                got["h"].append((new == y[f]).astype(int) - (old == y[f]))
                for k, v in (("dom", np.full(len(f), i)), ("up", np.full(len(f), u)), ("old", old.astype(int)), ("new", new.astype(int))):
                    got[k].append(v)
        for k, v in got.items():
            setattr(self, k, np.concatenate(v))
        self.key, self.n = self.up * 10000 + self.old * 100 + self.new, len(domains)

    def of(self, domains):
        """Positions of the flips of these domains."""
        m = np.zeros(self.n, bool)
        m[domains] = True
        return np.flatnonzero(m[self.dom])


# ================================================================ the learned law of a flip
def transition_columns(F, learn, at):
    """Shrunken shares of corrections and of errors for (update, old label, new label), and the logarithm of the count. learn: flips that are counted."""
    U = len(F.menu)
    n = np.bincount(F.key[learn] * 3 + F.h[learn] + 1, minlength=U * 30000).reshape(-1, 3)
    q = n.reshape(U, -1, 3).sum(1) + 1.0
    q /= q.sum(1, keepdims=True)
    c, w = n[F.key[at]], q[F.up[at]]
    total = c.sum(1)
    return np.stack([(c[:, 2] + SHRINK * w[:, 2]) / (total + SHRINK), (c[:, 0] + SHRINK * w[:, 0]) / (total + SHRINK), np.log1p(total)], 1).astype(np.float32)


def design(F, ref, at, blend):
    """Feature matrices of the reference flips (label transitions out of fold: five folds of whole domains) and of the flips `at`."""
    i = F.of(ref)
    if blend:
        return i, F.X[i, :F.small], F.X[at, :F.small]
    fold = np.empty(F.n, int)
    fold[ref] = np.arange(len(ref)) % 5
    own, f = np.empty((len(i), 3), np.float32), fold[F.dom[i]]
    for j in range(5):
        own[f == j] = transition_columns(F, i[f != j], i[f == j])
    return i, np.concatenate([F.X[i], own], 1), np.concatenate([F.X[at], transition_columns(F, i, at)], 1)


def law(F, ref, at, blend=False):
    """Probabilities of (-1, 0, +1) for the flips `at`, learned on the reference domains `ref` only (in their given order)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    i, X, Xs = design(F, ref, at, blend)
    U, S = len(F.menu), 6
    n = np.bincount((F.up[i] * S + F.stratum[i]) * 3 + F.h[i] + 1, minlength=U * S * 3).reshape(U, S, 3).astype(float)
    n = np.where(n.sum(2, keepdims=True) > 0, n, n.sum(1, keepdims=True)) + 0.5
    table = (n / n.sum(2, keepdims=True))[F.up[at], F.stratum[at]]
    if len(np.unique(F.h[i])) < 2 or not len(at):
        return table
    m = (HistGradientBoostingClassifier(max_iter=CFG["hgb_blend"], learning_rate=0.08, random_state=0) if blend else
         HistGradientBoostingClassifier(max_iter=CFG["hgb"], learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)).fit(X, F.h[i])
    p = np.zeros((len(at), 3))
    p[:, m.classes_ + 1] = m.predict_proba(Xs)
    lam = len(ref) / (len(ref) + PRIOR)
    return lam * p + (1 - lam) * table


def per_domain(F, at, values):
    """Sums over the flips of each domain and update, divided by the number of images: values [g, flips] -> [g, domains, updates]."""
    U = len(F.menu)
    where = F.dom[at] * U + F.up[at]
    return np.stack([np.bincount(where, v, F.n * U) for v in np.atleast_2d(values)]).reshape(-1, F.n, U) / N_POOL


# ================================================================ W1, W2: one candidate, whole update
def whole_rule(F, ref, cal, new, by_type=None):
    """Decisions for the domains `new`. by_type: a type for each calibration domain; then the score of a type is its largest score."""
    at = F.of(np.concatenate([cal, new]))
    deploy = per_domain(F, at, low(GAMMAS, law(F, ref, at)))[:, :, 0] > 0
    s = harm_scores(deploy[:, cal], np.broadcast_to(F.gain[cal, 0], (len(GAMMAS), len(cal))))
    if by_type is not None:
        s = np.array([s[by_type == t].max() for t in dict.fromkeys(by_type.tolist())])
    g = rank_index(s)
    return np.zeros(len(new), bool) if g is None else deploy[g, new], g


def hash_order(rows, split, cond, seed):
    """[Part C] Conditions in the order of SHA-256 of 'cag|<split>|<condition>|<seed>'."""
    return np.array(sorted(rows, key=lambda i: hashlib.sha256(f"cag|{split}|{cond[i]}|{seed[i]}".encode()).hexdigest()))


def halves(rows, split, cond, seed):
    o = hash_order(rows, split, cond, seed)
    return o[:len(o) // 2], o[len(o) // 2:]


def batches(cond, rows):
    return [BATCH[cond[i].split("|")[2]] for i in rows]


def job_c1_c2(paths, c, kind, rows, cond, seed, folds):
    """One candidate and stream seed. rows: its conditions in the tables; folds of C1 as (scored, calibration) positions in rows.
    Returns the decisions of C1 [cells], of C2 [splits, cells], and the grid indices in use."""
    F, n = Flips(paths, rows, batches(cond, range(len(rows))), kind, [c]), len(rows)
    one, two, used = np.zeros(n, bool), np.zeros((len(SPLITS), n), bool), dict(C1=[], C2=[])
    for te, dv in folds:
        ref, cal = halves(dv, 0, cond, seed)
        one[te], g = whole_rule(F, ref, cal, te)
        used["C1"].append(g)
    typ = np.array([x.split("|")[0] for x in cond])
    for j, s in enumerate(SPLITS):
        for t in dict.fromkeys(typ.tolist()):
            te = np.flatnonzero(typ == t)
            ref, cal = halves(np.flatnonzero(typ != t), s, cond, seed)
            two[j, te], g = whole_rule(F, ref, cal, te)
            used["C2"].append(g)
    return one, two, used


def job_c3(paths, c, k, t, cond, seed):
    """Division k of D-split: 5 types reference, 9 types calibration, one score for each type; all stream seeds together."""
    typ = np.array([x.split("|")[0] for x in cond])
    cal_types, fit_types = division(k, t)
    keep = np.flatnonzero(np.isin(typ, [t, *cal_types, *fit_types]))
    F = Flips(paths, keep, batches(cond, keep), "W1", [c])
    ref = hash_order(np.flatnonzero(np.isin(typ[keep], fit_types)), k, [cond[i] for i in keep], [seed[i] for i in keep])
    cal, new = np.flatnonzero(np.isin(typ[keep], cal_types)), np.flatnonzero(typ[keep] == t)
    adapt, g = whole_rule(F, ref, cal, new, typ[keep][cal])
    return keep[new], adapt, g


# ================================================================ P: menu, gated updates, choice, self-tuning
def nested_values(F, at, p, cut):
    """Estimates of whole and gated updates [g, domains, updates], and the gain of every gated update in images."""
    v = low(GAMMAS, p)
    keep = v[ONE] > cut
    gated = np.bincount((F.dom[at] * len(F.menu) + F.up[at])[keep], F.h[at][keep], F.n * len(F.menu)).reshape(F.n, -1)
    return per_domain(F, at, v), per_domain(F, at, v * keep), np.rint(gated).astype(int)


def nested_rule(F, whole, gated, gated_gain, credit):
    """[METHODS 4.2] The candidate with the largest credited value at Gamma = 1.106 is fixed. Whole updates stand first, so they win ties."""
    V = np.concatenate([whole, whole + credit * (gated - whole)], 2)
    pick, n = V[ONE].argmax(1), np.arange(F.n)
    return V[:, n, pick] > 0, np.broadcast_to(np.concatenate([F.gain, gated_gain], 1)[n, pick], (len(V), F.n))


def blend_rule(F, whole):
    """CAG-blend: whole updates only, the best update again at every Gamma."""
    pick = whole.argmax(2)
    return np.take_along_axis(whole, pick[..., None], 2)[..., 0] > 0, F.gain[np.arange(F.n)[None], pick]


RULES = [*((t, c) for t in CUTS for c in CREDITS), "CAG-blend"]


def rule_outputs(F, at, p, p_blend, rules=tuple(RULES)):
    """For each rule: (deploys?, gain of the deployed predictor) at every grid value and domain."""
    values, out = {}, {}
    for r in rules:
        if r == "CAG-blend":
            out[r] = blend_rule(F, per_domain(F, at, low(GAMMAS, p_blend)))
        else:
            if r[0] not in values:
                values[r[0]] = nested_values(F, at, p, r[0])
            out[r] = nested_rule(F, *values[r[0]], r[1])
    return out


def self_tune(F, ref):
    """[METHODS 4.2] The rule with the largest mean gain, on reference domains only: laws out of fold, calibrated on one half and measured on the other."""
    at = F.of(ref)
    fold = np.empty(F.n, int)
    fold[ref] = np.arange(len(ref)) % 5
    f, p, b = fold[F.dom[at]], np.zeros((len(at), 3)), np.zeros((len(at), 3))
    for j in range(5):
        learn = ref[np.arange(len(ref)) % 5 != j]
        p[f == j], b[f == j] = law(F, learn, at[f == j]), law(F, learn, at[f == j], blend=True)
    mean = {}
    for r, (deploy, gain) in rule_outputs(F, at, p, b).items():
        total = 0
        for cal, measured in ((ref[::2], ref[1::2]), (ref[1::2], ref[::2])):
            g = rank_index(harm_scores(deploy[:, cal], gain[:, cal]))
            total += 0.0 if g is None else float((deploy[g, measured] * gain[g, measured]).mean())
        mean[r] = total / 2
    top = max(mean.values())
    return DEFAULT if mean[DEFAULT] == top else next(r for r in RULES if mean[r] == top)


def job_c4(paths, rows, cond, seed, t, split):
    """One stream seed, scored type and split: decisions and gains of P and of P-reg for the conditions of the scored type."""
    typ = np.array([x.split("|")[0] for x in cond])
    F, te = Flips(paths, rows, batches(cond, range(len(rows))), "P", (0, 1, 2)), np.flatnonzero(typ == t)
    ref, cal = halves(np.flatnonzero(typ != t), split, cond, seed)
    rule = self_tune(F, ref)
    at = F.of(np.concatenate([cal, te]))
    blend = rule == "CAG-blend"
    p = law(F, ref, at, blend)
    deploy, gain = rule_outputs(F, at, p, p, (rule,))[rule]
    g = rank_index(harm_scores(deploy[:, cal], gain[:, cal]))
    ad = np.zeros(len(te), bool) if g is None else deploy[g, te]
    out = dict(rows=te, deploy=ad, gain=ad * (gain[0, te] if g is None else gain[g, te]), rule=str(rule), index=g)
    ad, k = regression_rule(F, ref, cal, te, at)
    return dict(out, reg_deploy=ad, reg_gain=ad * k)


def regression_rule(F, ref, cal, te, at):
    """P-reg: a regressor predicts the outcome of a flip; flips with a positive prediction are kept; the update with the largest sum; a calibrated threshold."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    i, X, Xs = design(F, ref, at, False)
    if not len(i) or not len(at):
        return np.zeros(len(te), bool), np.zeros(len(te), int)
    m = HistGradientBoostingRegressor(max_iter=CFG["hgb"], learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0).fit(X, F.h[i])
    v = m.predict(Xs)
    keep, where = v > 0, F.dom[at] * len(F.menu) + F.up[at]
    total = np.bincount(where[keep], v[keep], F.n * len(F.menu)).reshape(F.n, -1) / N_POOL
    kept = np.rint(np.bincount(where[keep], F.h[at][keep], F.n * len(F.menu))).astype(int).reshape(F.n, -1)
    n, pick = np.arange(F.n), total.argmax(1)
    deploy, gain = total[n, pick] > THRESHOLDS[:, None], np.broadcast_to(kept[n, pick], (len(THRESHOLDS), F.n))
    g = rank_index(harm_scores(deploy[:, cal], gain[:, cal]))
    return (np.zeros(len(te), bool) if g is None else deploy[g, te]), gain[0, te]


# ================================================================ the four comparisons
def analyse_cag(data, model, P, raw, folds, pool, folder):
    """P: panels by candidate; raw: decisions of the gate; folds: candidate -> scheme (b) of the scores."""
    paths, seeds, d0 = write_table(data, model, folder), data.seeds[model], P["tent"]
    cond, seed, typ = d0["cond"].tolist(), d0["seed"].tolist(), d0["type"]
    n, S = len(cond), {s: np.flatnonzero(d0["seed"] == s) for s in seeds}
    jobs, where = [], []
    for c, name in enumerate(CANDS):
        for kind in ("W1", "W2"):
            for s in seeds:
                i = S[s]
                ff = [(te - i[0], dv - i[0]) for te, dv in folds[name] if te[0] in i]
                jobs.append((ME, "job_c1_c2", paths, c, kind, i, [cond[j] for j in i], [seed[j] for j in i], ff))
                where.append(("C12", name, kind, i))
        for k in range(CFG["cag_divisions"]):
            for t in types_of(d0):
                jobs.append((ME, "job_c3", paths, c, k, t, cond, seed))
                where.append(("C3", name, "W1", k))
    for s in seeds:
        i = S[s]
        for t in types_of(d0):
            for split in SPLITS:
                jobs.append((ME, "job_c4", paths, i, [cond[j] for j in i], [seed[j] for j in i], t, split))
                where.append(("C4", i, split))
    N = CFG["cag_divisions"]
    A = {(c, k): dict(C1=np.zeros(n, bool), C2=np.zeros((2, n), bool), used=dict(C1=[], C2=[], C3=[])) for c in CANDS for k in ("W1", "W2")}
    for c in CANDS:
        A[c, "W1"]["C3"] = np.zeros((N, n), bool)
    four = {k: np.zeros((2, n), v) for k, v in (("deploy", bool), ("gain", int), ("reg_deploy", bool), ("reg_gain", int))}
    chosen = {}
    for w, q in zip(where, pool.map(jobs), strict=True):
        if w[0] == "C12":
            a = A[w[1], w[2]]
            a["C1"][w[3]], a["C2"][:, w[3]] = q[0], q[1]
            for k in ("C1", "C2"):
                a["used"][k] += q[2][k]
        elif w[0] == "C3":
            A[w[1], w[2]]["C3"][w[3], q[0]] = q[1]
            A[w[1], w[2]]["used"]["C3"].append(q[2])
        else:
            for k, v in four.items():
                v[w[2], w[1][q["rows"]]] = q[k]
            chosen[q["rule"]] = chosen.get(q["rule"], 0) + 1
    out = {x: {c: {} for c in CANDS} for x in ("C1", "C2", "C3")}
    label = {"W1": "CAG-style, whole update", "W2": "CAG-style, whole update, the two other updates as evidence (check)"}
    for (c, kind), a in A.items():
        d = P[c]
        k, sd = d["k"], BOOT_SEED[c]
        for x, gates in (("C1", {"D1": "main, types represented"}), ("C2", {"D3": "main, unseen type", "D2": "unseen type"}), ("C3", {"D-split": "disjoint types", "D-split-type": "disjoint types"})):
            if x not in a:
                continue
            q = decide(k, a[x])
            out[x][c][label[kind]] = dict(summary(d, q), against={}, folds=len(a["used"][x]), folds_never_adapt=sum(g is None for g in a["used"][x]), folds_at_the_smallest_gamma=sum(g == 0 for g in a["used"][x]),
                                          gamma=[None if g is None else float(GAMMAS[g]) for g in a["used"][x]])
            if len(np.atleast_2d(a[x])) > 1:
                each = [summary(d, decide(k, v)) for v in a[x]]
                out[x][c][label[kind]]["over_splits"] = {f: [min(e[f] for e in each), max(e[f] for e in each)] for f in ("false_adapt", "regret_pp")}
            for g, kd in gates.items():
                p, r = raw[c][g] if x != "C3" else (v[:N] for v in raw[c][g])
                gate = decide(k, act(p, r)[0])
                out[x][c][label[kind]]["against"][g] = dict(compare(d, q, gate, sd), kind=kd, gate=summary(d, gate))
    out["C4"] = own_form(typ, P, four, chosen)
    return out


def own_form(typ, P, four, chosen):
    """C4: its own table. Share of conditions harmed, mean gain over the frozen model, share deployed; averaged over the two splits."""
    seed, K = BOOT_SEED["condition"], np.stack([P[c]["k"] for c in CANDS], 1)

    def row(deploy, gain):
        deploy, gain = np.atleast_2d(deploy), np.atleast_2d(gain)
        return dict(harmed_pct=100 * float((deploy & (gain <= 0)).mean()), deployed_pct=100 * float(deploy.mean()), gain_pp=type_interval(typ, gain.mean(0), seed, 100 / N_POOL))
    one, best = np.ones(len(K), bool), K.max(1)
    rows = {"CAG-Nest (our implementation, separate pool)": row(four["deploy"], four["gain"]), "gain regression with a calibrated threshold (check)": row(four["reg_deploy"], four["reg_gain"])}
    rows.update({f"always {NAME[c]}": row(one, K[:, j]) for j, c in enumerate(CANDS)})
    rows["best of the three with labels"] = row(best > 0, np.maximum(best, 0))
    g = four["gain"].mean(0)
    return dict(rows=rows, minus_always={NAME[c]: type_interval(typ, g - K[:, j], seed, 100 / N_POOL) for j, c in enumerate(CANDS)}, rules_chosen_by_self_tuning=chosen, conditions=len(K))
