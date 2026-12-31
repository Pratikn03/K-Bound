#!/usr/bin/env python3
"""
summarize.py -- render the tables quoted in BETA_SWEEP_FINDINGS.md straight out
of beta_sweep_results.json, so every number in the memo is reproducible.

Run:  python3 summarize.py            (prints)
      python3 summarize.py --write    (also writes beta_sweep_tables.txt)
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "beta_sweep_results.json")))
LINES: list[str] = []


def p(s=""):
    LINES.append(s)
    print(s)


def sweep_table(key):
    p(f"--- sweep: {key}")
    p(f"{'rule':32s} {'yield':>6s} {'regret':>8s} {'FA_u':>6s} {'FA_c':>6s} "
      f"{'commit_acc':>10s} {'nADAPT':>7s} {'nFREEZE':>7s} {'nABSTAIN':>8s}")
    for r in R["sweep"][key]:
        p(f"{r['rule']:32s} {r['yield_']:6.3f} {r['regret']:8.4f} {r['FA_u']:6.3f} "
          f"{r['FA_c']:6.3f} {r['commit_acc']:10.3f} {r['n_adapt']:7d} "
          f"{r['n_freeze']:7d} {r['n_abstain']:8d}")
    p()


def crux_table(key):
    p(f"--- soundness crux: {key}")
    p(f"{'beta':>8s} {'n_out':>6s} {'commit_sign_ok':>14s} {'95% CI':>16s} "
      f"{'n_in':>6s} {'in:frac D>0':>11s} {'in:mean|D|':>10s} {'in:AUC(M)':>9s} "
      f"{'|gamma|<=beta':>13s}")
    for c in R["crux"][key]:
        o, i = c["outside_band"], c["inside_band"]
        dv = R["drift_validity"][key][str(c["beta"])]
        ci = f"[{o['sign_match_ci'][0]:.3f},{o['sign_match_ci'][1]:.3f}]" \
            if o["n"] else "[  -  ,  -  ]"
        smr = f"{o['sign_match_rate']:.4f}" if o["n"] else "  -   "
        fp = f"{i['frac_delta_pos']:.3f}" if i["n"] else "  -  "
        md = f"{i['mean_abs_delta']:.4f}" if i["n"] else "  -   "
        au = f"{i['auc_of_M_within_band']:.3f}" if i["n"] else "  -  "
        p(f"{c['beta']:8.4f} {o['n']:6d} {smr:>14s} {ci:>16s} {i['n']:6d} "
          f"{fp:>11s} {md:>10s} {au:>9s} {dv['coverage_of_declared_class']:13.3f}")
    p()


def beta_table():
    p("--- declared beta vs. the beta the data actually needed")
    p(f"{'dataset|split|M':32s} {'AUC':>6s} {'beta_hat(q90)':>13s} {'beta_hat(q95)':>13s} "
      f"{'beta_sound_min':>14s} {'ratio':>7s} {'yield@bsm':>9s}")
    for k in R["beta_derivation"]:
        bd, bs = R["beta_derivation"][k], R["beta_sound_min"][k]
        auc = R["M_quality"][k]["on_target_cells"]["auc_vs_sign_delta"]
        ratio = (bs["beta_sound_min"] / bd["beta_hat_q90"]
                 if bd["beta_hat_q90"] > 0 else float("inf"))
        p(f"{k:32s} {auc:6.3f} {bd['beta_hat_q90']:13.4f} {bd['beta_hat_q95']:13.4f} "
          f"{bs['beta_sound_min']:14.4f} {ratio:7.1f} "
          f"{bs['yield_at_beta_sound_min']:9.3f}")
    p("  beta_sound_min = smallest beta with ZERO committed sign errors on the")
    p("  target cells. It is an ORACLE diagnostic (uses labels); it is the number")
    p("  a deployer would have had to declare, versus beta_hat which is what they")
    p("  could have declared from dev data alone.")
    p()


def operating_point_table():
    """What the deployer actually gets at the beta they could have declared."""
    p("--- the operating point at the DECLARED beta_hat(q90)")
    p(f"{'dataset|split|M':32s} {'beta_hat':>9s} {'yield':>6s} {'n_commit':>8s} "
      f"{'commit_err':>10s} {'frac cells violating C_beta':>27s}")
    for k in R["beta_derivation"]:
        bh = round(R["beta_derivation"][k]["beta_hat_q90"], 6)
        c = [x for x in R["crux"][k] if abs(x["beta"] - bh) < 1e-9][0]
        o = c["outside_band"]
        dv = R["drift_validity"][k][str(c["beta"])]
        sw = [r for r in R["sweep"][k] if r["rule"].startswith("population")
              and abs(r["beta"] - bh) < 1e-9][0]
        err = (f"{1 - o['sign_match_rate']:.4f}" if o["n"] else "  n/a ")
        p(f"{k:32s} {bh:9.4f} {sw['yield_']:6.3f} {o['n']:8d} {err:>10s} "
          f"{1 - dv['coverage_of_declared_class']:27.3f}")
    p("  commit_err is the rate at which the population rule's committed action has")
    p("  the WRONG sign. thm:headline promises 0.000 whenever the declared class holds.")
    p()


def cluster_table(key):
    p(f"--- cluster-robust 95% intervals (regret): {key}")
    p(f"{'beta':>10s} " + " ".join(
        f"{c+' (k)':>28s}" for c in ("condition", "corruption_family", "severity")))
    for b, per in R["cluster_ci"][key].items():
        cells = []
        for c in ("condition", "corruption_family", "severity"):
            v = per[c]
            lo, hi = v["regret_ci"]
            cells.append(f"[{lo:.4f},{hi:.4f}] k={v['n_clusters']}")
        p(f"{b:>10s} " + " ".join(f"{s:>28s}" for s in cells))
    p("  (k = number of clusters resampled; k=6 and k=2 are far too few to be")
    p("   primary evidence and are reported only for completeness)")
    p()


def sensitivity_table(key):
    p(f"--- sensitivity to beta: {key}")
    cur = R["sensitivity_curve"][key]
    p(f"{'beta':>7s} {'yield':>7s} {'regret':>9s} {'FA_u':>7s} {'commit_acc':>10s}")
    for row in cur:
        if abs(round(row["beta"] / 0.02) * 0.02 - row["beta"]) < 1e-9:
            ca = row["commit_acc"]
            p(f"{row['beta']:7.3f} {row['yield_']:7.3f} {row['regret']:9.4f} "
              f"{row['FA_u']:7.4f} " + (f"{ca:10.4f}" if ca == ca else f"{'-':>10s}"))
    ys = [r["yield_"] for r in cur]
    rs = [r["regret"] for r in cur]
    p(f"  over beta in [0, 0.30]: yield {max(ys):.3f} -> {min(ys):.3f}, "
      f"regret {min(rs):.4f} -> {max(rs):.4f} "
      f"({max(rs)/min(rs) if min(rs)>0 else float('inf'):.0f}x span)")
    p()


def main():
    p("K-Bound beta-sweep frontier test -- generated tables")
    p(f"seed={R['meta']['seed']}  n_boot={R['meta']['n_boot']}")
    p()
    p("--- dataset sanity")
    for ds, s in R["sanity"].items():
        p(f"  {ds}: {s['n_cells']} cells, {s['n_conditions']} conditions, "
          f"{s['n_corruption_families']} corruption families, "
          f"{s['n_severities']} severities, "
          f"frac(Delta>0)={s['frac_delta_pos']:.3f}, "
          f"mean|Delta|={s['mean_abs_delta']:.4f}, "
          f"oracle_action mismatches={s['oracle_action_mismatch']}")
    p()
    beta_table()
    operating_point_table()
    for k in ("cifar10c|loco|M_atc4", "cifar10c|loco|M_gbm",
              "cifar10c|shipped|M_bhat", "imagenetc|loco|M_atc4",
              "imagenetc|shipped|M_bhat"):
        sweep_table(k)
        crux_table(k)
    for k in ("cifar10c|loco|M_atc4", "cifar10c|shipped|M_bhat"):
        cluster_table(k)
        sensitivity_table(k)
    p("--- matched-yield head-to-head (population rule vs. empirical rule)")
    for k, v in R["matched_yield"].items():
        p(f"{k:32s} beta*={v['beta_at_matched_yield']:.3f} "
          f"pop(y={v['population']['yield_']:.3f}, reg={v['population']['regret']:.4f}, "
          f"FA_c={v['population']['FA_c']:.4f}) vs "
          f"emp(y={v['empirical']['yield_']:.3f}, reg={v['empirical']['regret']:.4f}, "
          f"FA_c={v['empirical']['FA_c']:.4f})  "
          f"regret ratio={v['regret_ratio_pop_over_emp']:.2f}")
    p()
    p("--- does ANY beta match the empirical rule (>= its yield AND <= its regret)?")
    p("  beta=0 is the degenerate 'never abstain' plug-in case the paper itself")
    p("  declines to call a guarantee, so it is counted separately.")
    p(f"{'dataset|split|M':32s} {'any beta':>9s} {'any beta>0':>10s} "
      f"{'matching beta>0':>16s} {'best_pop_reg':>12s} {'emp_reg':>8s}")
    n_any = n_pos = n_tot = 0
    n_any_ho = n_pos_ho = n_tot_ho = 0
    for k, v in R["dominance"].items():
        emp = [r for r in R["sweep"][k] if r["rule"].startswith("empirical")][0]
        pos = [r for r in R["sweep"][k] if r["rule"].startswith("population")
               and r["beta"] > 0 and r["regret"] <= emp["regret"]
               and r["yield_"] >= emp["yield_"]]
        anyb = bool(v["any_beta_matches_empirical"])
        anypos = bool(pos)
        bstr = ",".join(f"{r['beta']:.4g}" for r in pos) or "-"
        p(f"{k:32s} {str(anyb):>9s} {str(anypos):>10s} {bstr:>16s} "
          f"{v['best_population_regret']:12.4f} {v['empirical_regret']:8.4f}")
        n_tot += 1
        n_any += anyb
        n_pos += anypos
        if not k.endswith("|shipped|M_bhat") and "|shipped|" not in k:
            n_tot_ho += 1
            n_any_ho += anyb
            n_pos_ho += anypos
    p(f"  ALL configs:              {n_any}/{n_tot} match at some beta; "
      f"{n_pos}/{n_tot} match at some beta > 0")
    p(f"  held-out-M configs only:  {n_any_ho}/{n_tot_ho} match at some beta; "
      f"{n_pos_ho}/{n_tot_ho} match at some beta > 0")

    if "--write" in sys.argv:
        with open(os.path.join(HERE, "beta_sweep_tables.txt"), "w") as fh:
            fh.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
