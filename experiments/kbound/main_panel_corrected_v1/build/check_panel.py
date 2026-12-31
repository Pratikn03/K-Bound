"""Compare ../panel/ with the saved main panel, cell by cell, and with the finished replication analysis. Writes ../panel_check.json.   python3.11 check_panel.py"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

W = Path(__file__).resolve().parents[1]
KB = W.parent
sys.path.insert(0, str(KB.parents[1]))
from kga.crossfit import controlled_grid_crossfit  # noqa: E402

M, IMAGES = ("tent", "eata", "sar"), 2000
read = lambda p: json.loads(Path(p).read_text())["records"]
old = {(m, s): read(KB / f"results/reconciled_panels_v1/source/cifar10c/per_condition_cifar10c_{m}_seed{s}.json") for m in M for s in range(5)}
new = {(m, s): read(W / f"panel/raw/seed{s}/per_condition_cifar10c_{m}_seed{s}.json") for m in M for s in range(5)}
tree = {(m, s): read(W / f"tree_new/experiments/kbound/results/reconciled_panels_v1/source/cifar10c/per_condition_cifar10c_{m}_seed{s}.json") for m in M for s in range(5)}
rep = json.loads((KB / "replication_cifar10c_sources/results/analysis.json").read_text())


def fit(rows, m, s):
    return controlled_grid_crossfit(np.array([r["Z"] for r in rows], float), np.array([r["B"] for r in rows], float), sample_ids=[f"{m}|seed={s}|condition={r['condition']}" for r in rows], alpha=0.1)


def compare(pairs):
    x, y = ([p[i] for p in pairs] for i in (0, 1))
    assert [(r["condition"], r["Z_names"]) for r in x] == [(r["condition"], r["Z_names"]) for r in y]
    a0 = np.array([[r["a0"] for r in q] for q in (x, y)])
    Z = np.array([[r["Z"] for r in q] for q in (x, y)])
    B = 100 * np.array([[r["B"] for r in q] for q in (x, y)])
    d = np.abs(B[1] - B[0])
    return dict(cells=len(x), frozen_accuracy_equal=int((a0[0] == a0[1]).sum()), frozen_accuracy_largest_difference_images=float(np.abs(a0[0] - a0[1]).max() * IMAGES),
                pre_features_exactly_equal_cells=int((Z[0][:, :3] == Z[1][:, :3]).all(1).sum()), pre_features_largest_difference=float(np.abs(Z[0][:, :3] - Z[1][:, :3]).max()),
                mean_benefit_pp=dict(old=float(B[0].mean()), new=float(B[1].mean())), benefit_equal_cells=int((d <= 1e-7).sum()),
                benefit_absolute_difference_pp=dict(mean=float(d.mean()), largest=float(d.max())),
                sign_changes=dict(positive_to_not_positive=int(((B[0] > 0) & (B[1] <= 0)).sum()), not_positive_to_positive=int(((B[0] <= 0) & (B[1] > 0)).sum())),
                cells_without_benefit=dict(old=int((B[0] <= 0).sum()), new=int((B[1] <= 0).sum())))


out = dict(by_adapter={}, by_adapter_and_seed={}, records_in_tree_new_equal_to_panel={}, crossfit_check={}, environments_of_the_new_cells=dict(Counter(f"{r['device_name']}, torch {r['torch']}" for q in new.values() for r in q)))
for m in M:
    out["by_adapter"][m] = compare([p for s in range(5) for p in zip(old[m, s], new[m, s])])
    for s in range(5):
        out["by_adapter_and_seed"][f"{m}_seed{s}"] = compare(list(zip(old[m, s], new[m, s])))
    k = ("condition", "B", "a0", "a_adapted", "Z", "b_hat", "eps_conformal", "kga_decision", "regime", "oracle_action")
    out["records_in_tree_new_equal_to_panel"][m] = all(all(r[x] == q[x] for x in k) for s in range(5) for r, q in zip(new[m, s], tree[m, s]))
    act, reg = Counter(), 0.0
    for s in range(5):
        c = fit(tree[m, s], m, s)
        a = [str(x) for x in c.action]
        act.update(a)
        reg += sum(max(r["B"], 0) - (r["B"] if x == "ADAPT" else 0) for r, x in zip(tree[m, s], a))
    q = rep["panels"]["M0"][m]["primary"]
    out["crossfit_check"][m] = dict(equal_to_replication_analysis=[act[x] for x in ("ADAPT", "FREEZE", "ABSTAIN")] == [q[x] for x in ("adapt", "freeze", "abstain")] and abs(100 * reg / 2160 - q["regret_pp"]["kga"]) < 1e-6, actions={x: act[x] for x in ("ADAPT", "FREEZE", "ABSTAIN")}, regret_pp=100 * reg / 2160)
p = W / "panel_check.json"
p.write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps({k: v for k, v in out.items() if k != "by_adapter_and_seed"}, indent=1))
for k, v in out["by_adapter_and_seed"].items():
    print(k, {a: round(b, 4) for a, b in v["mean_benefit_pp"].items()}, "equal", v["benefit_equal_cells"], "max", round(v["benefit_absolute_difference_pp"]["largest"], 3), v["sign_changes"])
