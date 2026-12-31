#!/usr/bin/env python3
"""T3 - the population frontier rule on ImageNet-C, against KGA.

DESIGN (written before the first execution). Mirrors revision_r1/e11.

Panel: reconciled ImageNet-C, 135 cells per candidate = 3 corruptions (gaussian,
shot and impulse noise; all noise types) x 3 severities x 3 class-balance
protocols x 5 stream seeds. Per stream seed there are 27 cells, 9 per corruption.

For every candidate, stream seed and held-out corruption t:
  Margin M   isotonic map from mean confidence to accuracy fitted on the 18 cells
             of the two other corruptions (frozen and adapted pooled: 36 points).
             M = map(post-adapt confidence) - map(pre-adapt confidence) on the 9
             cells of t. gamma = B - M.
  Budget     e11's procedure: each development corruption u is held out in turn and
             beta_t is the largest of the resulting 90th-percentile |gamma| values
             (quantile method "higher"). With three corruptions there are only TWO
             development corruptions, so each inner map is fitted on ONE corruption
             (9 cells, 18 points), and the "higher" 90th percentile of 9 values is
             their MAXIMUM. beta_t is therefore the maximum |gamma| over the 18
             development cells: more conservative than on CIFAR-10-C, where it was
             the maximum of five 90th percentiles of 72 cells each.
  Rule       ADAPT if M > beta, FREEZE if M < -beta, else ABSTAIN; declared beta and
             the fixed grid 0, 0.02, 0.05, 0.10, 0.20.

Secondary variant "pooled": same, with the five seeds pooled (map on 90 cells; inner
map on 45; 90th percentile of 45 cells). It gives the frontier rule the same
development records as KGA variant (ii).

KGA on the same cells:
  (i)   per seed, held-out corruption, GBRT config A, as e11. e11's 30% calibration
        gives 6 of 18 cells, for which the exact-rank radius at alpha = 0.10 is
        infinite (it needs 9), so KGA could only abstain. The canonical library
        rule kga.crossfit uses max(9, 30%); it is applied here: 9 fit, 9 calibration
        cells, radius = largest calibration residual. The 6-cell version is reported as a count only.
  (ii)  five seeds pooled, held-out corruption, GBRT config B (as t1 / e8). The
        primary KGA comparator, being the only one with a usable sample.
  (iii) the published canonical cross-fit (per seed, random folds, corruption NOT
        held out): an in-distribution reference, not a like-for-like comparison.

Reported: e11's fields (corr(M, B) overall, by seed and by held-out corruption;
quantiles of |M|, |gamma|, |B|; declared-beta range; share of cells with |gamma| <=
beta; actions, false ADAPT / FREEZE, wrong rate, commitment, regret; agreement with
KGA), plus always-adapt / always-freeze regret and KGA's point rule.

Reproduction check: margin / act / score are restated from e11 because importing
e11 executes it and overwrites its result file. The same code is first run on
CIFAR-10-C and must equal the stored e11 frontier results (tolerance 1e-9 on
correlation, beta range and every frontier count, which e11 reproduced across platforms).

Retrospective, descriptive, small: 9 scored cells per fit, dependent cells, one checkpoint.

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3.11 experiments/kbound/revision_r3_transfer_map/t3_frontier_imagenetc.py
"""
from __future__ import annotations

import numpy as np
from r3_common import CANDIDATES, R1, fit_eval, load, load_imagenet, primary_folds, stored, write
from sklearn.isotonic import IsotonicRegression

from kga.calibration_value import grouped_roles
from kga.crossfit import controlled_grid_crossfit

PRE_CONF, POST_CONF = 1, 4
BETAS = (0.0, 0.02, 0.05, 0.10, 0.20)


# --- restated from revision_r1/e11_frontier_real_grid.py ---
def margin(dev, tgt):
    conf = np.concatenate([[r["z"][PRE_CONF] for r in dev], [r["z"][POST_CONF] for r in dev]])
    acc = np.concatenate([[r["frozen_score"] for r in dev], [r["candidate_score"] for r in dev]])
    ir = IsotonicRegression(out_of_bounds="clip").fit(conf, acc)
    return ir.predict([r["z"][POST_CONF] for r in tgt]) - ir.predict([r["z"][PRE_CONF] for r in tgt])


def act(lo, hi):
    return np.where(lo > 0, 1, np.where(hi < 0, -1, 0))


def score(a, B):
    wrong = ((a == 1) & (B <= 0)) | ((a == -1) & (B >= 0))
    return dict(adapt=int((a == 1).sum()), freeze=int((a == -1).sum()), abstain=int((a == 0).sum()),
                false_adapt=int(((a == 1) & (B <= 0)).sum()), false_freeze=int(((a == -1) & (B >= 0)).sum()),
                wrong=float(wrong.mean()), commit=float((a != 0).mean()), regret=float((np.maximum(B, 0) - B * (a == 1)).mean()))
# --- end ---


def frontier(rows, blocks):
    """M and declared beta; `blocks` are index lists within which the design is run."""
    M, beta = np.empty(len(rows)), np.empty(len(rows))
    for idx in blocks:
        envs = sorted({rows[i]["environment"] for i in idx})
        for t in envs:
            dev = [rows[i] for i in idx if rows[i]["environment"] != t]
            g = [i for i in idx if rows[i]["environment"] == t]
            M[g] = margin(dev, [rows[i] for i in g])
            q = []
            for u in envs:
                if u != t:
                    inner = [r for r in dev if r["environment"] == u]
                    gam = np.array([r["B"] for r in inner]) - margin([r for r in dev if r["environment"] != u], inner)
                    q.append(np.quantile(np.abs(gam), 0.9, method="higher"))
            beta[g] = max(q)
    return M, beta


def seed_blocks(rows):
    return [[i for i, r in enumerate(rows) if r["seed"] == s] for s in range(5)]


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else float("nan")


def rules(M, beta, B):
    return {name: (np.broadcast_to(b, B.shape), act(M - b, M + b)) for name, b in [("declared", beta)] + [(f"{x:.2f}", x) for x in BETAS]}


def reproduce():
    ref = stored(R1, "e11_frontier_real_grid.json")["candidates"]
    out = {}
    for c in CANDIDATES:
        rows = load(c)
        B = np.array([r["B"] for r in rows])
        M, beta = frontier(rows, seed_blocks(rows))
        d = [abs(corr(M, B) - ref[c]["corr_M_Delta"]), abs(beta.min() - ref[c]["declared_beta_range"][0]), abs(beta.max() - ref[c]["declared_beta_range"][1])]
        for w in ref[c]["rules"]:
            b, a = rules(M, beta, B)[w["beta"]]
            d += [abs(v - w["frontier"][k]) for k, v in score(a, B).items()] + [abs((np.abs(B - M) <= b).mean() - w["holds"])]
        out[c] = float(max(d))
    return dict(max_abs_difference=out, passed=max(out.values()) <= 1e-9)


def kga_per_seed(rows):
    p, r, inf6 = np.empty(len(rows)), np.empty(len(rows)), 0
    for idx in seed_blocks(rows):
        sub = [rows[i] for i in idx]
        for fit, cal, sc in primary_folds(sub, "family", 0):
            inf6 += len(sc) * int(np.isinf(fit_eval([sub[i] for i in fit], [sub[i] for i in cal], [sub[i] for i in sc], "A", "B")[1]))
            order = cal + fit
            g = [idx[i] for i in sc]
            p[g], r[g] = fit_eval([sub[i] for i in order[9:]], [sub[i] for i in order[:9]], [sub[i] for i in sc], "A", "B")[:2]
    return p, r, inf6


def kga_pooled(rows):
    p, r = np.empty(len(rows)), np.empty(len(rows))
    for e in sorted({x["environment"] for x in rows}):
        g = [i for i, x in enumerate(rows) if x["environment"] == e]
        roles = grouped_roles([x for x in rows if x["environment"] != e], salt=f"environment:{e}:all:all")
        p[g], r[g] = fit_eval(roles["fit"], roles["cal"], [rows[i] for i in g], "B", "y")[:2]
    return p, r


def kga_canonical(rows):
    p, r = np.empty(len(rows)), np.empty(len(rows))
    for idx in seed_blocks(rows):
        q = controlled_grid_crossfit([rows[i]["z"] for i in idx], [rows[i]["B"] for i in idx], alpha=0.10, sample_ids=[rows[i]["sid"] for i in idx])
        p[idx], r[idx] = q.prediction, q.radius
    return p, r


def main():
    rep = reproduce()
    print("REPRODUCTION (e11 on CIFAR-10-C)", rep)
    if not rep["passed"]:
        raise SystemExit("reproduction check failed")
    res = {}
    for c in CANDIDATES:
        rows = load_imagenet(c)
        n = len(rows)
        assert n == 135
        B = np.array([r["B"] for r in rows])
        env, seeds = np.array([r["environment"] for r in rows]), np.array([r["seed"] for r in rows])
        p1, r1, inf6 = kga_per_seed(rows)
        kg = {"i_per_seed_heldout": (p1, r1), "ii_pooled_heldout": kga_pooled(rows), "iii_canonical_in_distribution": kga_canonical(rows)}
        out = dict(n=n, abs_benefit_median=float(np.median(np.abs(B))), frac_B_positive=float((B > 0).mean()), mean_B=float(B.mean()),
                   always_adapt=score(np.ones(n, int), B), always_freeze=score(-np.ones(n, int), B), kga_6cell_calibration_infinite_radius_cells=inf6,
                   kga={k: dict(**score(act(p - r, p + r), B), inclusion=float((np.abs(p - B) <= r).mean()), mean_radius=float(r.mean()),
                                point=score(np.sign(p).astype(int), B)) for k, (p, r) in kg.items()}, frontier={})
        for variant, blocks in (("per_seed", seed_blocks(rows)), ("pooled", [list(range(n))])):
            M, beta = frontier(rows, blocks)
            gam = np.abs(B - M)
            v = dict(corr_M_Delta=corr(M, B), corr_by_seed=[corr(M[seeds == s], B[seeds == s]) for s in range(5)],
                     corr_by_heldout_corruption={e: corr(M[env == e], B[env == e]) for e in sorted(set(env))},
                     sign_agreement=float((np.sign(M) == np.sign(B)).mean()), abs_M_quantiles={q: float(np.quantile(np.abs(M), q)) for q in (.5, .9, 1.0)},
                     abs_gamma_quantiles={q: float(np.quantile(gam, q)) for q in (.5, .9, 1.0)}, declared_beta_range=[float(beta.min()), float(beta.max())],
                     declared_beta_median=float(np.median(beta)), rules=[])
            for name, (b, a) in rules(M, beta, B).items():
                v["rules"].append(dict(beta=name, holds=float((gam <= b).mean()), frontier=score(a, B), against_kga={
                    k: dict(same_action=float((a == (z := act(p - r, p + r))).mean()), opposite=float((a * z == -1).mean()),
                            frontier_only_commit=float(((a != 0) & (z == 0)).mean()), kga_only_commit=float(((z != 0) & (a == 0)).mean()))
                    for k, (p, r) in kg.items()}))
            out["frontier"][variant] = v
        res[c] = out
    write("t3_frontier_imagenetc.json", dict(analysis="T3", betas=BETAS, reproduction=rep, candidates=res))
    s = lambda x: f"{x['adapt']:3}/{x['freeze']:3}/{x['abstain']:3} fA {x['false_adapt']:3} fF {x['false_freeze']:3} wrong {100 * x['wrong']:5.1f}% regret {100 * x['regret']:.3f}pp"  # noqa: E731
    for c, o in res.items():
        print(f"\n{c}: |B| med {o['abs_benefit_median']:.4f} mean B {o['mean_B']:.4f} B>0 {100 * o['frac_B_positive']:.0f}%  6-cell inf {o['kga_6cell_calibration_infinite_radius_cells']}/135")
        for k in ("always_adapt", "always_freeze"):
            print(f"  {k:30} {s(o[k])}")
        for k, v in o["kga"].items():
            print(f"  {k:30} {s(v)} incl {100 * v['inclusion']:.1f} rad {v['mean_radius']:.4f} | point {s(v['point'])}")
        for k, v in o["frontier"].items():
            print(f"  frontier {k}: corr {v['corr_M_Delta']:.3f} seeds {np.round(v['corr_by_seed'], 2)} by type { {a: round(b, 2) for a, b in v['corr_by_heldout_corruption'].items()} } sign {100 * v['sign_agreement']:.0f}% "
                  f"|M| {[round(x, 3) for x in v['abs_M_quantiles'].values()]} |g| {[round(x, 3) for x in v['abs_gamma_quantiles'].values()]} beta {np.round(v['declared_beta_range'], 3)}")
            for r in v["rules"]:
                print(f"    beta {r['beta']:>8} holds {100 * r['holds']:5.1f}% {s(r['frontier'])}")


if __name__ == "__main__":
    main()
