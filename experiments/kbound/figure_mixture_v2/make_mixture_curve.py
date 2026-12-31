"""Points of main Figure 5 (regret against the harmful fraction of a constructed stream), with the decisions of the gate
of main Table 7. Written on 31 December 2026.

The earlier points of this figure used the decisions that the generator of the records writes itself (a leave-one-cell-out
regressor). Here the decisions are those of the primary analysis: the five-fold cross-fit of the package (Protocol B), fitted
on the cells of one stream seed. Everything else is as before: Tent, stream seed 0, the recomputed records of the main
CIFAR-10-C panel, and the sampling of `mixing_pareto` in docs/research/kbound/scripts/cifar_tent_mps_v2.py (a cell is harmful
if its benefit is below -0.02; 200 cells per point; 200 draws; generator seed 0).

    python3.11 make_mixture_curve.py            writes mixture_curve.json next to this file

Input: ../main_panel_corrected_v1/panel/raw/seed{0..4}/per_condition_cifar10c_tent_seed{s}.json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KB = HERE.parent
sys.path.insert(0, str(KB.parents[1]))
from kga.crossfit import controlled_grid_crossfit  # noqa: E402

ALPHA, HELP_THR, SEED, POINTS, DRAWS = 0.10, 0.02, 0, 200, 200
FRACTIONS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]


def cells(seed):
    rec = json.loads((KB / f"main_panel_corrected_v1/panel/raw/seed{seed}/per_condition_cifar10c_tent_seed{seed}.json").read_text())["records"]
    assert len(rec) == 432 and all(r["method"] == "tent" and r["seed"] == seed for r in rec)
    col = lambda k: np.array([r[k] for r in rec], float)  # noqa: E731
    ids = [f"tent|seed={seed}|condition={r['condition']}" for r in rec]
    return dict(Z=np.array([r["Z"] for r in rec], float), B=col("B"), a0=col("a0"), aa=col("a_adapted"), ids=ids)


def decisions(d):
    """ADAPT / FREEZE / ABSTAIN of the primary analysis (as job_primary of analyze_replication.py)."""
    q = controlled_grid_crossfit(d["Z"], d["B"], sample_ids=d["ids"], alpha=ALPHA, n_folds=5, n_estimators=250, max_depth=2,
                                 learning_rate=0.05, subsample=0.8, random_state=0)
    assert q.protocol["status"] == "ok"
    return np.where(q.prediction - q.radius > 0, "ADAPT", np.where(q.prediction + q.radius < 0, "FREEZE", "ABSTAIN"))


def curve(dec, a0, aa, B):
    """mixing_pareto of the generator, unchanged: regret of each policy on streams with a share p of harmful cells."""
    served = np.where(dec == "ADAPT", aa, a0)
    oracle = np.maximum(a0, aa)
    reg = {"always_adapt": oracle - aa, "always_freeze": oracle - a0, "KGA": oracle - served}
    H, NH = np.where(B < -HELP_THR)[0], np.where(~(B < -HELP_THR))[0]
    rng, out = np.random.default_rng(SEED), []
    for p in FRACTIONS:
        acc = {k: [] for k in reg}
        for _ in range(DRAWS):
            n = int(round(p * POINTS))
            ids = np.concatenate([rng.choice(H, n, replace=True), rng.choice(NH, POINTS - n, replace=True)])
            for k in reg:
                acc[k].append(reg[k][ids].mean())
        out.append({"p_harmful": p, **{k: float(np.mean(v)) for k, v in acc.items()}})
    return out, int(len(H)), int(len(NH))


def main():
    import sklearn
    counts = {}
    for s in range(5):
        d = cells(s)
        dec = decisions(d)
        counts[s] = {a: int((dec == a).sum()) for a in ("ADAPT", "FREEZE", "ABSTAIN")}
        counts[s]["false_adapt"] = int(((dec == "ADAPT") & (d["B"] <= 0)).sum())
        if s == 0:
            c, nh, nn = curve(dec, d["a0"], d["aa"], d["B"])
            regret0 = float((np.maximum(d["a0"], d["aa"]) - np.where(dec == "ADAPT", d["aa"], d["a0"])).mean())
    total = {a: sum(counts[s][a] for s in counts) for a in ("ADAPT", "FREEZE", "ABSTAIN", "false_adapt")}
    out = dict(note="Main Figure 5: Tent, stream seed 0, decisions of the primary cross-fit (Protocol B).", scikit_learn=sklearn.__version__,
               numpy=np.__version__, harmful_cells_seed0=nh, other_cells_seed0=nn, kga_regret_seed0=regret0, decisions_by_stream_seed=counts,
               decisions_all_seeds=total, curve=c)
    (HERE / "mixture_curve.json").write_text(json.dumps(out, indent=1) + "\n")
    print("scikit-learn", sklearn.__version__, "| all seeds A/F/U:", total["ADAPT"], total["FREEZE"], total["ABSTAIN"], "false ADAPT:", total["false_adapt"])
    print("seed 0:", counts[0], "harmful cells:", nh, "others:", nn, "KGA regret seed 0: %.5f" % regret0)
    for k, name in (("always_adapt", "always-adapt"), ("always_freeze", "always-freeze"), ("KGA", "KGA")):
        print(name, " ".join(f"({p['p_harmful']},{p[k]:.5f})" for p in c))


if __name__ == "__main__":
    main()
