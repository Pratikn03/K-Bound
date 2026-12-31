"""Part A of PLAN.md: the gate, the designs with a held-out type, the simpler rules, the results H1 to H11, transfer between models."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from c100_base import (ALPHA, AR, BETTER, BOOT_SEED, CAL_SHARE, CANDS, CFG, E1, FAMILIES, FAMILY, FEW, NONE, R4, SEED0, TRADE, TYPES, WORSE,
                       _stable_order, compare, controlled_grid_crossfit, cut, decide, exact_radius, loss, number, points, s7, summary, take, types_of)

ME = "c100_gate"
DESIGNS = {"D1": "types represented", "D1-group": "types represented, whole condition groups", "U1": "type held out, shared design of the earlier study",
           "D2": "type held out, radius from seen types", "D3": "type held out, radius from held-out types", "D3-type": "type held out, largest type radius",
           "D-split": "disjoint types, pooled residuals", "D-split-type": "disjoint types, largest type radius", "D-family": "family held out"}
FITS = ("Z", "B", "ids", "cond", "type", "group", "seed", "a0", "aa", "k")


# ================================================================ fits, one job each; every array holds cells with finite features only
def rank_radius(values):
    """The ceil((1 - alpha)(n + 1))-th smallest value: for cells, and for the radii of types."""
    return exact_radius(values, ALPHA)


def job_d1(d):
    """[A5, A7] One stream seed: the cross-fit of the package, unchanged, and the predictions of the calibration cells of each fold,
    which it does not return. The copy made here must give the same predictions and radii to the last digit."""
    ids, n = d["ids"].tolist(), len(d["B"])
    q = controlled_grid_crossfit(d["Z"], d["B"], sample_ids=ids, alpha=ALPHA, n_folds=5, **dict(E1.GBRT["A"]))
    if q.protocol["status"] != "ok":
        raise RuntimeError(f"cross-fit failed: {q.protocol.get('reason')}")
    p, r, folds = np.full(n, np.nan), np.full(n, np.nan), []
    order = _stable_order(ids, salt="score-fold", random_state=0)
    for f in range(5):
        te = order[f::5]
        rest = sorted(set(range(n)) - set(te))
        rest = [rest[i] for i in _stable_order([ids[i] for i in rest], salt=f"calibration-fold:{f}", random_state=0)]
        m = math.ceil(CAL_SHARE * len(rest))
        cal, fit = np.array(rest[:m]), np.array(rest[m:])
        model = s7.fit(d["Z"][fit], d["B"][fit])
        pc = model.predict(d["Z"][cal])
        p[te], r[te] = model.predict(d["Z"][te]), rank_radius(np.abs(pc - d["B"][cal]))
        folds.append(dict(score=np.sort(te), cal=cal, cal_prediction=pc, fit=len(fit)))
    if not (np.array_equal(p, q.prediction) and np.array_equal(r, q.radius)):
        raise RuntimeError("the calibration cells are not those of controlled_grid_crossfit")
    return p, r, folds, [f["score_ids_sha256"] for f in q.protocol["folds"]]


def group_folds(d, cand, seed):
    """[A5] D1 by group: (scored, calibration, fitting cells) of the 5 folds, by whole condition groups."""
    names = np.array([f"{cand}|seed={seed}|group={g}" for g in d["group"].tolist()])
    groups = sorted(set(names.tolist()))
    order = [groups[i] for i in _stable_order(groups, salt="score-fold-group", random_state=0)]
    cells = {g: np.flatnonzero(names == g) for g in groups}
    out = []
    for f in range(5):
        te, rest = order[f::5], sorted(set(groups) - set(order[f::5]))
        rest = [rest[i] for i in _stable_order(rest, salt=f"calibration-fold-group:{f}", random_state=0)]
        m = math.ceil(CAL_SHARE * len(rest))
        out.append(tuple(np.concatenate([cells[g] for g in part]) for part in (te, rest[:m], rest[m:])))
    return out


def job_d1_group(d, cand, seed):
    p, r, folds = np.full(len(d["B"]), np.nan), np.full(len(d["B"]), np.nan), []
    for te, cal, fit in group_folds(d, cand, seed):
        model = s7.fit(d["Z"][fit], d["B"][fit])
        p[te], r[te] = model.predict(d["Z"][te]), rank_radius(np.abs(model.predict(d["Z"][cal]) - d["B"][cal]))
        folds.append(dict(score=np.sort(te), cal=cal, fit=len(fit)))
    return p, r, folds


def job_nested(d):
    """[A7] One stream seed. N[i, t]: prediction for cell i by a model fitted without type t and without the type of cell i.
    P[i]: prediction by the model fitted without the type of cell i, the final model of D3."""
    types, typ = types_of(d), d["type"]
    N, P = np.full((len(typ), len(types)), np.nan), np.full(len(typ), np.nan)
    for a, t in enumerate(types):
        rest = typ != t
        P[~rest] = s7.fit(d["Z"][rest], d["B"][rest]).predict(d["Z"][~rest])
        for b, u in enumerate(types[:a]):
            keep = rest & (typ != u)
            model = s7.fit(d["Z"][keep], d["B"][keep])
            N[typ == u, a], N[typ == t, b] = model.predict(d["Z"][typ == u]), model.predict(d["Z"][typ == t])
    return P, N


def nested_radii(d, N):
    """D3 and D3-type: for each scored type the pooled radius and the largest type radius."""
    types, res = types_of(d), np.abs(N - d["B"][:, None])
    pooled = {t: rank_radius(res[d["type"] != t, a]) for a, t in enumerate(types)}
    by_type = {t: rank_radius([rank_radius(res[d["type"] == u, a]) for u in types if u != t]) for a, t in enumerate(types)}
    return pooled, by_type


def division(k, t, types=TYPES, n_cal=9):
    """[A7] Division k (0 to 19) for a scored type: (calibration types, fitting types)."""
    others = [u for u in types if u != t]
    order = np.random.default_rng([SEED0, 5, k + 1, types.index(t) + 1]).permutation(len(others))
    return [others[i] for i in order[:n_cal]], [others[i] for i in order[n_cal:]]


def job_split(d, k, t, n_cal=9):
    """[A7] D-split and D-split-type: one division and one scored type, all stream seeds together."""
    cal, fit = division(k, t, types_of(d), n_cal)
    te, f = np.flatnonzero(d["type"] == t), np.isin(d["type"], fit)
    model = s7.fit(d["Z"][f], d["B"][f])
    res = [np.abs(model.predict(d["Z"][d["type"] == u]) - d["B"][d["type"] == u]) for u in cal]
    return te, model.predict(d["Z"][te]), rank_radius(np.concatenate(res)), rank_radius([rank_radius(x) for x in res])


def job_family(d):
    """[A7] D-family, one stream seed."""
    fam = np.array([FAMILY[t] for t in d["type"].tolist()])
    p, r = np.full(len(fam), np.nan), np.full(len(fam), np.nan)
    for f in FAMILIES:
        te, rest = fam == f, fam != f
        res = []
        for g in FAMILIES:
            if g != f:
                keep = rest & (fam != g)
                res.append(np.abs(s7.fit(d["Z"][keep], d["B"][keep]).predict(d["Z"][fam == g]) - d["B"][fam == g]))
        p[te], r[te] = s7.fit(d["Z"][rest], d["B"][rest]).predict(d["Z"][te]), rank_radius(np.concatenate(res))
    return p, r


def job_held_out(d, cand, seed, t):
    """D2 and D3 by held_out of s7_unseen_type_designs, unchanged."""
    return AR.job_u23(d, cand, seed, t)


def job_u1(d, cand):
    """U1 = e1_coverage_factorial, variant shared/family/B, by its own functions."""
    return AR.job_u1(d, cand)


def job_only_d1(d):
    p, r, *_ = job_d1(d)
    return p, r


# ================================================================ all designs of one model
def fit_designs(panels, pool, what=("D1", "D1-group", "U1", "D2", "D3", "D-split", "D-family")):
    """panels: candidate -> arrays. Returns candidate -> design -> {p, r} in the order of the panel, NaN for cells without finite
    features, and what the simpler rules need (folds, nested predictions)."""
    jobs, where = [], []
    add = lambda f, i, c, *a: (jobs.append((ME, f, *a)), where.append((c, f, i)))  # noqa: E731
    for c, d in panels.items():
        fin = np.flatnonzero(d["finite"])
        one = {k: d[k][fin] for k in FITS}
        for s in sorted(set(d["seed"].tolist())):
            i = np.flatnonzero(one["seed"] == s)
            e = take(one, i)
            if "D1" in what:
                add("job_d1", fin[i], c, {k: e[k] for k in ("Z", "B", "ids")})
            if "D1-group" in what:
                add("job_d1_group", fin[i], c, e, c, s)
            if "D3" in what:
                add("job_nested", fin[i], c, e)
                for t in types_of(e):
                    add("job_held_out", fin[i], c, e, c, s, t)
            if "D-family" in what:
                add("job_family", fin[i], c, e)
        if "U1" in what:
            add("job_u1", fin, c, one, c)
        if "D-split" in what:
            for k in range(CFG["divisions"]):
                for t in types_of(one):
                    add("job_split", fin, c, one, k, t)
    out = {c: dict(folds=[], group_folds=[], hashes=[], N=np.full((len(d["B"]), len(types_of(d))), np.nan)) for c, d in panels.items()}

    def put(c, design, i, p, r, row=None):
        shape = (2, len(panels[c]["B"])) if row is None else (2, CFG["divisions"], len(panels[c]["B"]))
        x = out[c].setdefault(design, np.full(shape, np.nan))
        if row is None:
            x[0, i], x[1, i] = p, r
        else:
            x[0, row, i], x[1, row, i] = p, r
    check = {}
    turn = {}
    for (c, f, i), q in zip(where, pool.map(jobs), strict=True):
        d = panels[c]
        if f == "job_d1":
            put(c, "D1", i, q[0], q[1])
            out[c]["folds"] += [dict(x, score=i[x["score"]], cal=i[x["cal"]]) for x in q[2]]
            out[c]["hashes"] += q[3]
        elif f == "job_d1_group":
            put(c, "D1-group", i, q[0], q[1])
            out[c]["group_folds"] += [dict(x, score=i[x["score"]], cal=i[x["cal"]]) for x in q[2]]
        elif f == "job_nested":
            e = {k: d[k][i] for k in ("type", "B")}
            pooled, by_type = nested_radii(e, q[1])
            put(c, "D3", i, q[0], np.array([pooled[t] for t in e["type"].tolist()]))
            put(c, "D3-type", i, q[0], np.array([by_type[t] for t in e["type"].tolist()]))
            out[c]["N"][i] = q[1]
        elif f == "job_held_out":
            te, d2, d3 = q
            put(c, "D2", i[te], *d2)
            check.setdefault(c, []).append((i[te], d3))
        elif f == "job_family":
            put(c, "D-family", i, *q)
        elif f == "job_u1":
            put(c, "U1", i, *q)
        else:
            n = turn[c] = turn.get(c, -1) + 1
            te, p, r, r_type = q
            put(c, "D-split", i[te], p, r, n // len(types_of(d)))
            put(c, "D-split-type", i[te], p, r_type, n // len(types_of(d)))
    for c, rows in check.items():                        # [A7] the new function must agree with held_out to the last digit
        for i, (p, r) in rows:
            if not (np.array_equal(out[c]["D3"][0, i], p) and (out[c]["D3"][1, i] == r).all()):
                raise RuntimeError("the nested predictions do not give the radius of held_out")
    return out


# ================================================================ measures of a design
def act(p, r):
    """ADAPT and FREEZE. A cell without a prediction is neither: ABSTAIN."""
    with np.errstate(invalid="ignore"):
        return p - r > 0, p + r < 0


def point(p):
    with np.errstate(invalid="ignore"):
        return p > 0


def measure(d, p, r, seed):
    """[A7] Everything reported for a design. p, r: [cells] or [divisions, cells]; divisions are averaged for each cell."""
    P, R, k, n = np.atleast_2d(p), np.atleast_2d(r), d["k"], len(d["k"])
    ad, fr = act(P, R)
    with np.errstate(invalid="ignore"):
        inc = np.abs(P - d["B"]) <= R                    # a cell without a prediction counts as not included
    types, gate, m = types_of(d), decide(k, ad), len(P)
    by = {t: 100 * float(inc[:, d["type"] == t].mean()) for t in types}
    one = np.ones(n, bool)
    others = dict(always_adapt=decide(k, one), always_freeze=decide(k, ~one), point_rule=decide(k, point(P)))
    fr_n, ab_n = fr.sum() / m, (~ad & ~fr).sum() / m
    out = dict(summary(d, gate), freeze=number(fr_n), abstain=number(ab_n), false_freeze=number((fr & (k >= 0)).sum() / m), divisions=m,
               included=float(inc.sum() / m), inclusion_pct=100 * float(inc.mean()), inclusion_by_type_pct=by, inclusion_lowest_type_pct=min(by.values()),
               types_below_80=[t for t in types if by[t] < 80], types_below_90=[t for t in types if by[t] < 90],
               mean_radius_pp=100 * float(R[np.isfinite(R)].mean()) if np.isfinite(R).any() else None, infinite_radii=int(np.isinf(R).sum()),
               rules={c: summary(d, q) for c, q in others.items()}, minus_gate={c: compare(d, q, gate, seed) for c, q in others.items()},
               cells_B_positive=int((k > 0).sum()), cells_B_not_positive=int((k <= 0).sum()), mean_B_pp=points(k.sum(), n), cells_without_prediction=int((~np.isfinite(P)).any(0).sum()))
    if m > 1:
        each = [100 * float(x.mean()) for x in inc]
        out["over_divisions"] = dict(inclusion_pct=[min(each), max(each)], regret_pp=[f(points(decide(k, a)["regret"].sum(), n) for a in ad) for f in (min, max)],
                                     false_adapt=[f(int((a & (k <= 0)).sum()) for a in ad) for f in (min, max)])
    return out


def restores(m):
    """[A7] The reading of a design, fixed in advance."""
    x = Fraction(m["included"]).limit_denominator(10**6) * 100 / m["cells"]
    if x >= 87:
        return "restores inclusion" if not m["types_below_80"] else "restores pooled inclusion, but not for " + ", ".join(t.replace("_", " ") for t in m["types_below_80"])
    return "mostly restores inclusion" if x >= 84 else "does not restore inclusion"


# ================================================================ [A8] rules on the same predictions
STEP = np.arange(-120, 121) / 400                        # -30 to 30 points in steps of 0.25
GRID_REGRET = np.concatenate([[-np.inf], STEP, [np.inf]])
GRID_FEW = np.concatenate([STEP[120:], [np.inf]])


def tune_regret(p, k, w):
    """The margin with the lowest loss, ADAPT if prediction > margin; ties go to the larger margin."""
    ok = np.isfinite(p)
    p, k = p[ok], k[ok]
    ad = p[None] > GRID_REGRET[:, None]
    total = (np.maximum(k, 0) * ~ad).sum(1) + w * (np.maximum(-k, 0) * ad).sum(1)
    return float(GRID_REGRET[len(total) - 1 - int(np.argmin(total[::-1]))])


def tune_few(p, k):
    """The smallest margin with false ADAPT in at most 0.25% of the tuning cells."""
    ok = np.isfinite(p)
    p, bad = p[ok], k[ok] <= 0
    count = ((p[None] > GRID_FEW[:, None]) & bad).sum(1)
    return float(GRID_FEW[np.flatnonzero(count * FEW.denominator <= FEW.numerator * len(p))[0]])


TUNED = {"tuned margin, regret": ("regret", 1), "tuned margin, harm weight 5": ("regret", 5), "tuned margin, harm weight 20": ("regret", 20),
         "tuned margin, few false ADAPT": ("few", 1)}
CONSTANT = {"constant margin, 1 point": 0.01, "constant margin, 2 points": 0.02, "constant margin, 5 points": 0.05}


def tune(kind, p, k):
    return tune_few(p, k) if kind[0] == "few" else tune_regret(p, k, kind[1])


def above(p, margin):
    with np.errstate(invalid="ignore"):
        return np.isfinite(p) & (p > margin)


def median_margin(d, p, r):
    """The rule of rule_comparison.py, by its own function, on the cells that have a prediction."""
    ok = np.isfinite(p) & np.isfinite(r)
    e = dict(take(d, ok), p=p[ok], r=r[ok])
    e["act"] = AR.actions(e["p"], e["r"])
    acts, fitted = R4.rules(e)
    out = np.zeros(len(p), bool)
    out[np.flatnonzero(ok)] = acts["Fixed-margin three-way gate"] == "ADAPT"
    return out, fitted["margin"]


def margins_d1(d, q, kind, nested=False):
    """Decisions and margins for D1. Main: the calibration cells of the fold, with the predictions of that fold's model.
    nested (the check): the nested predictions of D3 on the other types, one margin for each type and stream seed."""
    p, out, used = q["D1"][0], np.zeros(len(d["k"]), bool), []
    if nested:
        return margins_d3(d, q, kind, p)
    for f in q["folds"]:
        m = tune(kind, f["cal_prediction"], d["k"][f["cal"]])
        out[f["score"]] = above(p[f["score"]], m)
        used.append(m)
    return out, used


def margins_d3(d, q, kind, p=None):
    """The nested predictions on the other types, of the same stream seed, that also set the D3 radius."""
    p, out, used = q["D3"][0] if p is None else p, np.zeros(len(d["k"]), bool), []
    for s in sorted(set(d["seed"].tolist())):
        for a, t in enumerate(types_of(d)):
            cal, te = (d["seed"] == s) & (d["type"] != t), (d["seed"] == s) & (d["type"] == t)
            m = tune(kind, q["N"][cal, a], d["k"][cal])
            out[te] = above(p[te], m)
            used.append(m)
    return out, used


def describe_margins(used):
    v = np.array(used)
    fin = v[np.isfinite(v)]
    return dict(number=len(v), negative=int((v < 0).sum()), always_adapt=int((v == -np.inf).sum()), never_adapt=int((v == np.inf).sum()),
                at_an_end_of_the_grid=int((~np.isfinite(v) | (np.abs(v) >= 0.30 - 1e-12)).sum()), median_pp=100 * float(np.median(fin)) if len(fin) else None,
                range_pp=[100 * float(fin.min()), 100 * float(fin.max())] if len(fin) else None)


def harm_weight(gate, other):
    """[A8] w*: the harm weight above which the gate has the lower loss. Sums of missed benefit and harm."""
    (mg, hg), (mo, ho) = gate, other
    if (mg, hg) == (mo, ho):
        return "equal"
    if hg < ho:
        return (mg - mo) / (ho - hg) if mg > mo else "always"
    if hg == ho:
        return "always" if mg < mo else "never"
    return "never"


def harm_weight_row(d, gate, other, seed):
    types = types_of(d)
    S = np.array([[x[d["type"] == t].sum() for t in types] for x in (gate["missed"], gate["harm"], other["missed"], other["harm"])], float)
    w = harm_weight(*(tuple(map(float, S[i:i + 2].sum(1))) for i in (0, 2)))
    draw = np.random.default_rng(seed).integers(0, len(types), (CFG["boot"], len(types)))
    mg, hg, mo, ho = S[:, draw].sum(2)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(hg < ho, np.where(mg > mo, (mg - mo) / (ho - hg), 0.0), np.where((hg == ho) & (mg <= mo), 0.0, np.inf))
    lo, hi = np.quantile(v, [0.025, 0.975], method="inverted_cdf")
    text = lambda x: "always" if x == 0 else "never" if x == np.inf else float(x)  # noqa: E731
    return dict(w_star=w, bootstrap95=[text(lo), text(hi)])


def simpler_rules(d, q, design, seed):
    """[A8] All opponents for D1 or D3 against the gate of the same design."""
    p, r = q[design]
    gate_ad, _ = act(p, r)
    gate = decide(d["k"], gate_ad)
    rows = {"point rule": (point(p), None, 1)}
    rows.update({n: (above(p, m), None, 1) for n, m in CONSTANT.items()})
    a, med = median_margin(d, p, r)
    rows["median-radius margin"] = (a, list(med.values()), 1)
    for n, kind in TUNED.items():
        rows[n] = (*(margins_d1 if design == "D1" else margins_d3)(d, q, kind), kind[1])
        if design == "D1" and kind[1] == 1:
            rows[n + " (check: other types)"] = (*margins_d1(d, q, kind, nested=True), 1)
    out = dict(gate=summary(d, gate), opponents={})
    for n, (adapt, used, w) in rows.items():
        o = decide(d["k"], adapt)
        c = compare(d, o, gate, seed, w)
        row = dict(summary(d, o), minus_gate=c, harm_weight_star=harm_weight_row(d, gate, o, seed), margins=describe_margins(used) if used else None)
        if w != 1:                                       # judged on the loss it was tuned for; the regret stands next to it
            row["loss_pp"], row["loss_of_the_gate_pp"] = (points(loss(x, w).sum(), len(d["k"])) for x in (o, gate))
            row["regret_minus_gate"] = compare(d, o, gate, seed)["loss_difference_pp"]
        out["opponents"][n] = row
    o = decide(d["k"], cut(d, p, gate_ad))
    out["same_number_of_adapt"] = dict(summary(d, o), minus_gate=compare(d, o, gate, seed))
    out["no_advantage_shown_over"] = [n for n in ("tuned margin, regret", "tuned margin, few false ADAPT") if out["opponents"][n]["minus_gate"]["verdict"] in (WORSE, NONE)]
    out["trade_off_with"] = [n for n in out["opponents"] if out["opponents"][n]["minus_gate"]["verdict"] == TRADE]
    out["gate_better_than"] = [n for n in out["opponents"] if out["opponents"][n]["minus_gate"]["verdict"] == BETTER]
    return out


# ================================================================ [A6] the eleven results
GATE_NAMES = dict(AR.GATES, atc_style_gate="Confidence map")          # not ATC: a map from mean confidence to accuracy, fitted on labeled cells of the other types
REP, PART, NOT, UNTESTABLE, CONTRA = AR.REP, AR.PART, AR.NOT, AR.UNTESTABLE, AR.CONTRA
RESULTS = {"H1": ("lower regret than always freeze", "basic check"), "H2": ("Tent: lower regret than always adapt", "main result"),
           "H3": ("EATA: lower regret than always adapt, not resolved", "main result"), "H4": ("SAR: higher regret than always adapt", "main result; a weakness of the gate"),
           "H5": ("almost no false ADAPT", "main result"), "H6": ("point rule: lower regret than the gate, many more false ADAPT", "secondary; a weakness of the gate"),
           "H7": ("inclusion near 90% with the types represented", "basic check"), "H8": ("inclusion clearly below 90% on an unseen type (U1)", "main result; a weakness of the gate"),
           "H9": ("a radius from held-out types raises pooled inclusion without false ADAPT (limit 84%)", "secondary"), "H10": ("regret under held-out types against always adapt", "secondary"),
           "H11": ("lower regret than each of the four simple gates", "secondary")}
ONLY = AR.ONLY
REF = {h: {a: Fraction(v) for a, v in by.items()} for h, by in AR.REFS.items()}
REF["H6"] = {a: v / 2160 for a, v in REF["H6"].items()}                                        # share of cells
NEW_LIMITS = dict(size=3, both=True, few=FEW, many=Fraction(1, 100), h8=(80, 87), untestable_h9=True)
OLD_LIMITS = dict(size=2, both=False, few=Fraction(5, 2160), many=Fraction(21, 2160), h8=(70, 80), untestable_h9=False)
EXPOSURE = Fraction(23, 960)                             # 23 cells with B <= 0 for each complete stream seed of 960 cells


def judge(cand, x, limits, exposure=EXPOSURE):
    """Verdicts of one model and candidate. x: measures of D1, U1, D3 and the simple gates. Shares and gaps are compared as fractions."""
    P, U1, U3 = x["D1"], x["U1"], x["D3"]
    n, size, few = P["cells"], limits["size"], limits["few"]
    R = {c: m["regret_images"] for c, m in P["rules"].items()}
    pct = lambda m: Fraction(m["included"]).limit_denominator(10**6) * 100 / m["cells"]  # noqa: E731

    def signed(h, m, c, resolved=True):
        ref = REF[h][cand]
        sgn = 1 if ref > 0 else -1
        g = sgn * Fraction(100 * (m["rules"][c]["regret_images"] - m["regret_images"]), AR.EVAL_IMAGES * m["cells"])
        if g <= 0:
            return NOT
        iv = m["minus_gate"][c]["loss_difference_pp"]
        sure = iv["side"] == sgn if limits["both"] else min(sgn * v for v in iv["bootstrap95"]) > 0
        return REP if abs(ref) / size <= g <= abs(ref) * size and (sure or not resolved) else PART

    out = {"H1": signed("H1", P, "always_freeze")}
    if cand == "tent":
        out["H2"] = signed("H2", P, "always_adapt")
    elif cand == "eata":
        out["H3"] = signed("H3", P, "always_adapt", resolved=False)
    else:
        out["H4"] = signed("H4", P, "always_adapt")
    testable = P["cells_B_not_positive"] >= exposure * n
    fa, pfa = P["false_adapt"], P["rules"]["point_rule"]["false_adapt"]
    out["H5"] = UNTESTABLE if not testable else NOT if fa > limits["many"] * n else REP if fa <= few * n and 2 * P["adapt"] >= P["cells_B_positive"] else PART
    ref = REF["H6"][cand] * n
    out["H6"] = (UNTESTABLE if not testable else NOT if not (R["point_rule"] < P["regret_images"] and pfa > fa)
                 else REP if pfa >= 10 * max(fa, 1) and ref / size <= pfa <= size * ref else PART)
    v = pct(P)
    out["H7"] = REP if 87 <= v <= 93 else PART if 84 <= v <= 96 else NOT
    x1, x3, (lo, hi) = pct(U1), pct(U3), limits["h8"]
    out["H8"] = REP if x1 <= lo else PART if x1 < hi else NOT
    good = x3 >= 84 and U3["false_adapt"] <= few * n and 2 * U3["regret_images"] <= U3["rules"]["always_freeze"]["regret_images"]
    out["H9"] = UNTESTABLE if limits["untestable_h9"] and x1 >= 87 else REP if good else PART if x3 >= 80 and x3 - x1 >= 10 else NOT
    out["H10"] = signed("H10", U3, "always_adapt", resolved=False)
    below = min(sum(g["regret_images"] > P["regret_images"] for g in x["gates"][v].values()) for v in ("own", "frozen"))
    out["H11"] = REP if below == 4 else PART if below >= 2 else NOT
    return dict(sorted(out.items(), key=lambda q: int(q[0][1:])))


def observed(h, x):
    """The numbers a verdict rests on."""
    P, U1, U3 = x["D1"], x["U1"], x["D3"]

    def gap(m, c):
        i = m["minus_gate"][c]["loss_difference_pp"]
        return (f"gap {i['mean']:+.3f}, bootstrap [{i['bootstrap95'][0]:+.3f}, {i['bootstrap95'][1]:+.3f}], t [{i['t95'][0]:+.3f}, {i['t95'][1]:+.3f}], "
                + ("resolved" if i["resolved"] else "not resolved"))
    q = P["rules"]["point_rule"]
    return {"H1": lambda: gap(P, "always_freeze"), "H2": lambda: gap(P, "always_adapt"), "H3": lambda: gap(P, "always_adapt"), "H4": lambda: gap(P, "always_adapt"),
            "H5": lambda: f"{P['false_adapt']} false ADAPT of {P['cells']:,} cells ({P['false_adapt_pct']:.2f}%); {P['adapt']:,} ADAPT; {P['cells_B_positive']:,} cells with B > 0, {P['cells_B_not_positive']:,} with B <= 0",
            "H6": lambda: f"false ADAPT {q['false_adapt']} ({q['false_adapt_pct']:.2f}%, point rule), {P['false_adapt']} (gate); regret {q['regret_pp']:.3f} against {P['regret_pp']:.3f}",
            "H7": lambda: f"{P['inclusion_pct']:.2f}%", "H8": lambda: f"{U1['inclusion_pct']:.2f}%",
            "H9": lambda: f"{U3['inclusion_pct']:.2f}% (U1: {U1['inclusion_pct']:.2f}%), {U3['false_adapt']} false ADAPT, regret {U3['regret_pp']:.3f} (always freeze {U3['rules']['always_freeze']['regret_pp']:.3f})",
            "H10": lambda: gap(U3, "always_adapt"),
            "H11": lambda: f"gate {P['regret_pp']:.3f}; " + "; ".join(f"{GATE_NAMES[g]} {v['regret_pp']:.3f}" for g, v in x["gates"]["own"].items())}[h]()


def model_verdicts(measures, seeds):
    """[A5, A6] measures: candidate -> D1, U1, D3, gates. None with fewer than two complete stream seeds; provisional with fewer than five."""
    if len(seeds) < 2:
        return None
    provisional = len(seeds) < 5
    out = {}
    for c, x in measures.items():
        new, old = judge(c, x, NEW_LIMITS), judge(c, x, OLD_LIMITS)
        for h, v in new.items():
            out.setdefault(h, {})[c] = dict(verdict=AR.cap(v, provisional), provisional=provisional, verdict_under_the_old_limits=AR.cap(old[h], provisional), observed=observed(h, x))
    return dict(sorted(out.items(), key=lambda q: int(q[0][1:])))


def joint_verdicts(one, two):
    """[A6] Over the two source models."""
    out = {}
    for h, by in one.items():
        out[h] = {}
        for c, v in by.items():
            a, b = v["verdict"], two[h][c]["verdict"]
            out[h][c] = dict(verdict=AR.over_checkpoints(a, b), rests_on_one_model=(a == UNTESTABLE) != (b == UNTESTABLE), provisional=v["provisional"] or two[h][c]["provisional"])
    return out


def shown(v):
    text = v["verdict"] + (" on a second benchmark" if v["verdict"] in (REP, PART, NOT) else "")
    return ("provisional: " if v["provisional"] else "") + text + (" (rests on one model; the other is not testable)" if v.get("rests_on_one_model") else "")


# ================================================================ [A6] transfer between the two source models
def job_transfer(fit, cal, Z):
    return AR.job_transfer(fit, cal, None, Z)


def transfer(panels, seeds, pool):
    """panels: model -> candidate -> arrays; seeds: complete for both models. T0, T1, T2 as in the replication protocol; the
    development cells come from the next stream seed. Order of the fitting rows: the grid."""
    names, jobs, where = list(panels), [], []
    for c in CANDS:
        for design, source, target in [("T0", m, m) for m in names] + [(t, a, b) for t in ("T1", "T2") for b in names for a in names if a != b]:
            S, T = panels[source][c], panels[target][c]
            for i, s in enumerate(seeds):
                dev = seeds[(i + 1) % len(seeds)]
                assert dev != s
                for t in types_of(T) if design == "T2" else [None]:
                    te = np.flatnonzero((T["seed"] == s) & T["finite"] & ((T["type"] == t) | (t is None)))
                    rows = np.flatnonzero((S["seed"] == dev) & S["finite"] & ((S["type"] != t) | (t is None)))
                    groups = sorted(set(S["group"][rows].tolist()))
                    groups = [groups[j] for j in _stable_order(groups, salt=f"transfer:{c}|{source}|seed={dev}", random_state=0)]
                    is_cal = np.isin(S["group"][rows], groups[:math.ceil(CAL_SHARE * len(groups))])
                    fit, cal = rows[~is_cal], rows[is_cal]
                    jobs.append((ME, "job_transfer", (S["Z"][fit], S["B"][fit]), (S["Z"][cal], S["B"][cal]), T["Z"][te]))
                    where.append(((c, design, source, target), te))
    raw = {}
    for (key, te), (p, r) in zip(where, pool.map(jobs), strict=True):
        x = raw.setdefault(key, np.full((2, len(panels[key[3]][key[0]]["B"])), np.nan))
        x[0, te], x[1, te] = p, r
    out = {c: [] for c in CANDS}
    for (c, design, source, target), (p, r) in raw.items():
        d = panels[target][c]
        use = np.isin(d["seed"], seeds)
        m = measure(take(d, use), p[use], r[use], BOOT_SEED[c])
        ref = next((x for x in out[c] if (x["design"], x["target"]) == ("T0", target)), None)
        out[c].append(dict(design=design, source=source, target=target, inclusion_minus_T0=m["inclusion_pct"] - ref["inclusion_pct"] if ref else 0.0, **m))
    return dict(stream_seeds=list(seeds), rows=out, wording={c: transfer_wording(out[c]) for c in CANDS})


def transfer_wording(rows):
    """[A6] From T1; both ordered pairs count."""
    pct = lambda r: Fraction(r["included"]).limit_denominator(10**6) * 100 / r["cells"]  # noqa: E731
    t1 = [r for r in rows if r["design"] == "T1"]
    v = [pct(r) for r in t1]
    text = "inclusion carried over" if min(v) >= 87 else "inclusion did not carry over" if min(v) < 80 else "inclusion carried over in part"
    named = [f"{r['source']} to {r['target']}" for r in t1 if r["false_adapt"] > FEW * r["cells"]]
    low = [r["target"] for r in rows if r["design"] == "T0" and pct(r) < 87]
    return (text + (f"; more than 0.25% false ADAPT: {', '.join(named)}" if named else "")
            + (f"; the reference T0 itself is below 87% for {', '.join(low)}, so the loss there is not due to the change of model alone" if low else ""))


def simple_gates(d):
    """The four simple gates of rule_comparison.py, thresholds from the other types; both versions for cells with features that are not finite."""
    return AR.simple_gates(d)


def analyse_gate(panels, pool):
    """Part A for one model. Returns results by candidate, and the raw decisions the other parts need."""
    raw = fit_designs(panels, pool)
    out = {}
    for c, d in panels.items():
        q, seed = raw[c], BOOT_SEED[c]
        m = {x: measure(d, q[x][0], q[x][1], seed) for x in DESIGNS}
        for x, v in m.items():
            v["reading"] = restores(v)
        d2 = decide(d["k"], act(*q["D2"])[0])            # [A7] the change in regret against D2 stands next to every reading
        for x in ("D3", "D3-type", "D-split", "D-split-type", "D-family"):
            m[x]["minus_D2"] = compare(d, decide(d["k"], act(*q[x])[0]), d2, seed)
        m["gates"] = simple_gates(d)
        out[c] = dict(designs=m, simpler_rules={x: simpler_rules(d, q, x, seed) for x in ("D1", "D3")}, bootstrap_seed=seed)
    return out, raw
