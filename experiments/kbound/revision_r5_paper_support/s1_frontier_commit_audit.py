#!/usr/bin/env python3
"""Audit of the commitments of the accuracy-scale frontier rule on CIFAR-10-C.

STATUS. Retrospective and descriptive. Added in revision, after the primary
results and the output of revision_r1/e11_frontier_real_grid.py were known.
Nothing here was pre-specified and no quantity was used to change a rule.

DESIGN. 2,160 cells per candidate (Tent, EATA, SAR): 5 stream seeds x 432
conditions, from reconciled_panels_v1/source/cifar10c.

Part A, the frontier rule under its declared budget. Same rule as e11, re-implemented
here because e11 writes its result file when imported:
  M      isotonic map from mean confidence to accuracy, fitted within a seed on
         labeled cells of the five other corruption types (frozen and adapted
         pooled); M = map(post-adapt confidence) - map(pre-adapt confidence).
  beta   for each held-out type t, the largest over the five development types u
         of the 90th percentile of |B - M_u|, M_u fitted without t and u.
  rule   ADAPT if M > beta, FREEZE if M < -beta, otherwise ABSTAIN.
  gamma  realized residual B - M. The budget is exceeded when |gamma| > beta.
         On an ADAPT cell the excess is favourable if gamma > beta (B larger than
         predicted) and adverse if gamma < -beta; on a FREEZE cell the reverse.
KGA on the same cells uses the e11 comparison design (primary regressor, fitted
and calibrated within the seed on the five other corruption types).

Part B, severity structure of the primary panel: signs and size of B, share of
total harm sum(max(-B, 0)), and regret of KGA (published primary design: random
cells held out, split salt 0, alpha = 0.10) and of always-adapt, per severity.

Regret is mean(max(B, 0) - B * adapt), in percentage points; ABSTAIN keeps the
frozen model. A decision is wrong if ADAPT with B <= 0 or FREEZE with B >= 0.
Cells share images, models and conditions, so all counts are descriptive.

RANDOMNESS. None beyond the fixed regressor seed (random_state=0) and the
hash-based fold order with salt 0. Tree fits can differ slightly between library
versions and platforms; both are recorded and stored outputs are compared.

Run from the repository root:
  python3.11 experiments/kbound/revision_r5_paper_support/s1_frontier_commit_audit.py
"""
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.isotonic import IsotonicRegression

HERE = Path(__file__).resolve().parent
R1 = HERE.parent / "revision_r1"
sys.path.insert(0, str(R1))
from e1_coverage_factorial import fit_eval, load, primary_folds  # noqa: E402  (import has no side effects)

PRE_CONF, POST_CONF = 1, 4
CANDS = ("tent", "eata", "sar")
# Values obtained by an independent earlier check; compared, never enforced.
VERIFIED = {
    "tent": dict(adapt=485, freeze=0, wrong=0, exceeded=77, favourable=50, adverse=27, always_adapt=0.80, severity5=0.477, harm_s1=94.2),
    "eata": dict(adapt=542, freeze=0, wrong=0, exceeded=148, favourable=132, adverse=16, always_adapt=0.33, severity5=0.552, harm_s1=98.3),
    "sar": dict(adapt=475, freeze=0, wrong=0, exceeded=34, favourable=34, adverse=0, always_adapt=0.03, severity5=0.809, harm_s1=100.0),
}


def margin(dev, tgt):
    conf = [r["z"][PRE_CONF] for r in dev] + [r["z"][POST_CONF] for r in dev]
    acc = [r["frozen_score"] for r in dev] + [r["candidate_score"] for r in dev]
    ir = IsotonicRegression(out_of_bounds="clip").fit(conf, acc)
    return ir.predict([r["z"][POST_CONF] for r in tgt]) - ir.predict([r["z"][PRE_CONF] for r in tgt])


def frontier(rows):
    """Margin and declared budget for every cell."""
    M, beta = np.empty(len(rows)), np.empty(len(rows))
    for seed in sorted({r["seed"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["seed"] == seed]
        envs = sorted({rows[i]["environment"] for i in idx})
        for t in envs:
            g = [i for i in idx if rows[i]["environment"] == t]
            dev = [rows[i] for i in idx if rows[i]["environment"] != t]
            M[g] = margin(dev, [rows[i] for i in g])
            q = []
            for u in envs:
                if u != t:
                    inner = [r for r in dev if r["environment"] == u]
                    res = np.array([r["B"] for r in inner]) - margin([r for r in dev if r["environment"] != u], inner)
                    q.append(np.quantile(np.abs(res), 0.9, method="higher"))
            beta[g] = max(q)
    return M, beta


def kga(rows, holdout):
    """KGA actions (1 ADAPT, -1 FREEZE, 0 ABSTAIN), primary regressor, per seed."""
    lo, hi = np.empty(len(rows)), np.empty(len(rows))
    for seed in range(5):
        idx = [i for i, r in enumerate(rows) if r["seed"] == seed]
        sub = [rows[i] for i in idx]
        for fit, cal, sc in primary_folds(sub, holdout, 0):
            g = [idx[i] for i in sc]
            p, e = fit_eval([sub[i] for i in fit], [sub[i] for i in cal], [sub[i] for i in sc], "A", "B")[:2]
            lo[g], hi[g] = p - e, p + e
    return np.where(lo > 0, 1, np.where(hi < 0, -1, 0))


def regret(a, B):
    return float(100 * (np.maximum(B, 0) - B * (a == 1)).mean())


def summary(a, B):
    fa, ff = int(((a == 1) & (B <= 0)).sum()), int(((a == -1) & (B >= 0)).sum())
    return dict(adapt=int((a == 1).sum()), freeze=int((a == -1).sum()), abstain=int((a == 0).sum()),
                false_adapt=fa, false_freeze=ff, wrong=fa + ff, regret_pp=regret(a, B))


def main():
    e11 = json.loads((R1 / "results/e11_frontier_real_grid.json").read_text())["candidates"]
    e1 = [r for r in json.loads((R1 / "results/e1_coverage_factorial.json").read_text())["rows"]
          if (r["pipeline"], r["holdout"], r["gbrt"], r["split_salt"]) == ("primary", "cell", "A", 0)]
    out, diffs = {}, []
    for c in CANDS:
        rows = load(c)
        B = np.array([r["B"] for r in rows])
        sev = np.array([r["condition"].split("|")[1] for r in rows])
        levels = sorted(set(sev.tolist()))
        M, beta = frontier(rows)
        gam = B - M
        a = np.where(M > beta, 1, np.where(M < -beta, -1, 0))
        com, exc = a != 0, np.abs(gam) > beta
        fav = com & exc & (gam * a > 0)
        kf, kp = kga(rows, "family"), kga(rows, "cell")
        one, zero = np.ones(len(B), int), np.zeros(len(B), int)
        fr = summary(a, B)
        A = dict(
            n=len(B), rule=fr, committed=int(com.sum()),
            committed_budget_exceeded=int((com & exc).sum()),
            committed_budget_exceeded_share=float((com & exc).sum() / com.sum()),
            exceeded_favourable=int(fav.sum()), exceeded_adverse=int((com & exc & ~fav).sum()),
            all_cells_budget_exceeded=int(exc.sum()), all_cells_within_budget_share=float((~exc).mean()),
            declared_budget_range=[float(beta.min()), float(beta.max())],
            adapt_by_severity={k: int(((a == 1) & (sev == k)).sum()) for k in levels},
            smallest_benefit_on_adapt=float(B[a == 1].min()),
            kga_heldout_type=summary(kf, B), kga_primary_design=summary(kp, B),
            regret_pp=dict(frontier=fr["regret_pp"], kga_heldout_type=regret(kf, B),
                           kga_heldout_type_stored_e11=100 * e11[c]["kga"]["regret"],
                           kga_primary_design=regret(kp, B), always_adapt=regret(one, B),
                           always_freeze=regret(zero, B), adapt_iff_severity5=regret(np.where(sev == "s5", 1, 0), B)))
        harm = np.maximum(-B, 0)
        S = {}
        for k in levels:
            q = sev == k
            S[k] = dict(n=int(q.sum()), B_le_0=int((B[q] <= 0).sum()), B_lt_0=int((B[q] < 0).sum()),
                        mean_benefit=float(B[q].mean()), harm_sum=float(harm[q].sum()),
                        harm_share=float(harm[q].sum() / harm.sum()),
                        kga_primary=summary(kp[q], B[q]), always_adapt_regret_pp=regret(one[q], B[q]),
                        always_freeze_regret_pp=regret(zero[q], B[q]))
        out[c] = dict(frontier_audit=A, severity=S)

        def chk(what, got, ref, tol, who=c):
            if abs(got - ref) > tol:
                diffs.append(dict(candidate=who, quantity=what, here=got, reference=ref))
        v = VERIFIED[c]
        for name, got in (("adapt", fr["adapt"]), ("freeze", fr["freeze"]), ("wrong", fr["wrong"]),
                          ("exceeded", A["committed_budget_exceeded"]), ("favourable", A["exceeded_favourable"]),
                          ("adverse", A["exceeded_adverse"])):
            chk("verified " + name, got, v[name], 0)
        chk("verified always_adapt", A["regret_pp"]["always_adapt"], v["always_adapt"], 0.005)
        chk("verified severity5", A["regret_pp"]["adapt_iff_severity5"], v["severity5"], 0.0005)
        chk("verified harm_s1", 100 * S["s1"]["harm_share"], v["harm_s1"], 0.05)
        f0 = e11[c]["rules"][0]
        assert f0["beta"] == "declared"
        st = f0["frontier"]
        for key in ("adapt", "freeze", "abstain", "false_adapt", "false_freeze"):
            chk("stored e11 frontier " + key, fr[key], st[key], 0)
            chk("stored e11 KGA " + key, A["kga_heldout_type"][key], e11[c]["kga"][key], 0)
        chk("stored e11 frontier regret_pp", fr["regret_pp"], 100 * st["regret"], 1e-9)
        chk("stored e11 share within budget", A["all_cells_within_budget_share"], f0["holds"], 1e-12)
        chk("stored e11 KGA regret_pp", A["regret_pp"]["kga_heldout_type"], 100 * e11[c]["kga"]["regret"], 1e-9)
        p = next(r for r in e1 if r["candidate"] == c)
        for key in ("adapt", "freeze", "abstain"):
            chk("stored e1 primary KGA " + key, A["kga_primary_design"][key], p[key], 0)
        chk("stored e1 primary KGA regret_pp", A["regret_pp"]["kga_primary_design"], 100 * p["regret"], 1e-9)

    fa = [out[c]["frontier_audit"] for c in CANDS]
    tot = {k: sum(x[k] for x in fa) for k in ("committed", "committed_budget_exceeded", "exceeded_favourable", "exceeded_adverse")}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/s1_frontier_commit_audit.json").write_text(json.dumps(dict(
        status="RETROSPECTIVE_DESCRIPTIVE_ADDED_IN_REVISION",
        versions=dict(numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__),
        platform=dict(system=platform.system(), machine=platform.machine()),
        candidates=out, totals=tot, differences_from_references=diffs), indent=1, allow_nan=False) + "\n")

    print("cand  ADAPT/FREEZE/ABST wrong exceeded  fav adv within%  ADAPT by severity")
    for c in CANDS:
        x = out[c]["frontier_audit"]
        r = x["rule"]
        print(f"{c:5} {r['adapt']:4}/{r['freeze']}/{r['abstain']} {r['wrong']:6} {x['committed_budget_exceeded']:4}/{x['committed']} "
              f"{x['exceeded_favourable']:4} {x['exceeded_adverse']:3} {100 * x['all_cells_within_budget_share']:6.1f}   {x['adapt_by_severity']}")
    print("total", tot)
    print("\nregret (pp)" + "".join(f"{k:>29}" for k in out["tent"]["frontier_audit"]["regret_pp"]))
    for c in CANDS:
        print(f"{c:11}" + "".join(f"{v:29.3f}" for v in out[c]["frontier_audit"]["regret_pp"].values()))
    print("\ncand sev    n  B<=0  B<0  mean B  harm%   KGA A/F/U (primary)  KGA regret  always-adapt")
    for c in CANDS:
        for k, s in out[c]["severity"].items():
            g = s["kga_primary"]
            print(f"{c:5} {k} {s['n']:5} {s['B_le_0']:5} {s['B_lt_0']:4} {s['mean_benefit']:7.4f} {100 * s['harm_share']:6.1f}"
                  f"   {g['adapt']:4}/{g['freeze']:3}/{g['abstain']:3} {g['regret_pp']:17.3f} {s['always_adapt_regret_pp']:12.3f}")
    print("\ndifferences from verified or stored references:", len(diffs))
    for d in diffs:
        print("  ", d)


if __name__ == "__main__":
    main()
