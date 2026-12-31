"""The gates, simple rules and intervals of analyze.py on STORED CIFAR-10-C records, with the corruption type as group.

The published values of s7 (D2, D3, comparators, gaps over types), s8 part C1 (scaled and constant radius) and s11
(cost-weighted gate) must come back through analyze.py's own functions. Reads stored files, writes nothing.

    OMP_NUM_THREADS=2 python tests/check_stored_cifar10c.py [tent eata sar]
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze as A  # noqa: E402
import numpy as np  # noqa: E402

KB = A.REPO / "experiments/kbound"
stored = {k: json.loads((A.R5 / f"results/{f}.json").read_text()) for k, f in
          dict(s7="s7_unseen_type_designs", s8="s8_other_panels_and_corrections", s11="s11_cost_weighted_rule").items()}


def load(cand):
    recs = []
    for s in range(5):
        f = KB / f"results/reconciled_panels_v1/source/cifar10c/per_condition_cifar10c_{cand}_seed{s}.json"
        recs += json.loads(f.read_text())["records"]
    d = {k: np.array([r[q] for r in recs]) for k, q in dict(B="B", a0="a0", aa="a_adapted", Z="Z", seed="seed", cond="condition").items()}
    d["type"] = np.array([c.split("|")[0] for c in d["cond"]])
    d["group"] = np.array([A.semantic_group(c) for c in d["cond"]])
    d["ids"] = np.array([f"{cand}|seed={s}|condition={c}" for s, c in zip(d["seed"], d["cond"])])
    d["clear_harmful"] = np.zeros(len(recs), bool)           # no image counts are stored for this panel
    return d


def main(cands):
    failures = 0
    for cand in cands:
        d, pub = load(cand), stored["s7"]["panels"][f"P1/{cand}"]
        pr, _ = A.held_out_gates(d, cand)
        ds, _ = A.scaled_gate(d, cand)
        comp, _ = A.s7.comparators(d)
        c1 = stored["s8"]["C_harm_weights"]["C1_pooled_seed_study"][f"cifar10c/{cand}"]
        lines = [(k, A.measures(d, p - r > 0, (p, r)), ref) for k, (p, r), ref in
                 [("D2", pr["D2"], pub["designs"]["D2"]), ("D3", pr["D3"], pub["designs"]["D3"]),
                  ("DS", ds["DS"], c1["rules"]["KGA_scaled"]), ("DS_constant", ds["DS_constant"], c1["rules"]["KGA_constant"])]]
        for k, x, y in lines:
            same = abs(x["regret_pp"] - y["regret_pp"]) < 1e-9 and all(x[q] == y[q] for q in ("adapt", "freeze", "abstain", "false_adapt"))
            extra = ""
            if "inclusion_pct" in y:
                same &= abs(x["inclusion_pct"] - y["inclusion_pct"]) < 1e-9 and abs(x["mean_radius_pp"] - 100 * y["mean_radius"]) < 1e-9
                extra = f" inclusion {x['inclusion_pct']:.3f} / {y['inclusion_pct']:.3f}"
            failures += not same
            print(f"{cand} {k}: here / stored: regret {x['regret_pp']:.6f} / {y['regret_pp']:.6f}, ADAPT {x['adapt']} / {y['adapt']}, "
                  f"FREEZE {x['freeze']} / {y['freeze']}, ABSTAIN {x['abstain']} / {y['abstain']}{extra} -> {'equal' if same else 'DIFFERENT'}")
        worst = max(abs(A.measures(d, a)["regret_pp"] - pub["comparators"][k]["regret_pp"]) for k, a in comp.items())
        gap_worst, n = 0.0, 0
        for g in ("D2", "D3"):
            base = pr[g][0] - pr[g][1] > 0
            for k, a in comp.items():
                x, y = A.regret_gap(d, a, base, cand, k), pub["gap_comparator_minus_kga"][g][k]
                gap_worst, n = max(gap_worst, abs(x["gap_pp"] - y["gap_pp"]), *np.abs(np.subtract(x["bootstrap95"], y["types"]["ci95"]))), n + 1
        cw_worst, sw = 0.0, stored["s11"]["panels"] if stored["s11"]["runtime"]["scikit_learn"] == A.sklearn.__version__ else None
        sw = sw or stored["s11"]["other_environment"]["panels"]
        for w in (1, 5, 20):
            for arm, name in (("DS_constant", "cost_weighted_constant"), ("DS", "cost_weighted_scaled")):
                act = ds[arm][0] > A.s11.factor(w) * ds[arm][1]
                here = float(A.s8.loss(d["B"], A.s8.binary(act), w).mean())
                cw_worst = max(cw_worst, abs(here - sw[f"cifar10c/{cand}"]["weights"][str(w)]["rules"][name]["loss_pp"]))
        failures += worst > 1e-9 or gap_worst > 1e-9 or cw_worst > 1e-9
        print(f"{cand}: {len(comp)} simple rules, largest regret difference {worst:.1e}; {n} gaps with bootstrap ends, largest difference "
              f"{gap_worst:.1e}; cost-weighted losses at w = 1, 5, 20, largest difference {cw_worst:.1e} (points)", flush=True)
    print("versions", A.versions(), "| failures:", int(failures))
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or A.METHODS))
