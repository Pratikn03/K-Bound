"""
check_anchor_collapse.py -- numerical check for THEORY_BETA_IMPOSSIBLE.

Theorem 2 (anchor-destruction) predicts: if the labeled anchor carries no
information about which deployment cell is which, then any budget derived from
it must revert to a *class-scale constant* -- specifically, to a quantile of the
marginal spread of the drift, which under a globally permuted benefit column is
the marginal spread of the benefit itself about its mean.

Concretely, the beta-sweep's declaration procedure is
    beta_hat = q_0.90( |Delta_dev - M_dev| )
with M cross-fit on labels.  Under the `shuffle_labels` perturbation of
adversarial_ablations.py, B is permuted GLOBALLY across all cells, so any
estimator fit on it converges to the constant E[B]; hence

    PREDICTION   beta_hat_shuffled ~= q_0.90( |B - mean(B)| )   over the pool.

That number is computable from the raw artifacts with no model fitting at all.
We compute it and compare it against the recorded shuffled beta_hat values in
adversarial_ablations_results.json.

Run:  python3 check_anchor_collapse.py
"""
import json, os, sys
import numpy as np

FS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # experiments/kbound/frontier_sweep_v1
sys.path.insert(0, FS)
import fs_common as F  # noqa: E402
from beta_sweep import is_source_like  # noqa: E402

out = {"script": os.path.basename(__file__),
       "prediction": "beta_hat under global label shuffle ~= q90(|B - mean B|)"}

abl = json.load(open(os.path.join(FS, "adversarial_ablations_results.json")))
A = abl["A1_A3_perturbation"]

for ds in ("cifar10c", "imagenetc"):
    cells = F.load_cells(ds)
    B = np.array([c.labels["B"] for c in cells])
    dev = np.array([is_source_like(c) for c in cells])
    pred = float(np.quantile(np.abs(B - B.mean()), 0.90))
    obs = {k: A[k]["beta_hat"] for k in A if k.startswith(ds) and k.endswith("shuffle_labels")}
    real = {k: A[k]["beta_hat"] for k in A if k.startswith(ds) and k.endswith("|real")}
    out[ds] = {
        "n_cells": int(len(B)),
        "n_dev_source_like": int(dev.sum()),
        "mean_B": float(B.mean()),
        "mean_abs_B": float(np.abs(B).mean()),
        "PREDICTED_beta_hat_shuffled_q90_abs_B_centred": pred,
        "OBSERVED_beta_hat_shuffled": obs,
        "OBSERVED_beta_hat_real": real,
        "ratio_observed_over_predicted": {k: v / pred for k, v in obs.items()},
        "inflation_shuffled_over_real": {
            k.replace("shuffle_labels", "real"): obs[k] / real[k.replace("shuffle_labels", "real")]
            for k in obs if k.replace("shuffle_labels", "real") in real},
    }

dest = os.path.join(os.path.dirname(os.path.abspath(__file__)), "anchor_collapse_check.json")
json.dump(out, open(dest, "w"), indent=1)
print(json.dumps(out, indent=1))
print("\nwrote", dest)
