#!/usr/bin/env python3
"""
leakage_check.py -- adversarial integrity check on the evidence margin M.

Three tests, all of which must pass for the beta-sweep result to mean anything:

  T1  M is a pure function of Z.  Permuting the LABELS of the cells being
      SCORED must leave their M values bit-identical.  (No self-leakage: a cell
      never sees its own benefit.)
  T2  M really is fit on the training folds' labels.  Permuting the labels of
      the TRAINING folds must change M.  (Otherwise M is not learning anything
      and the "held-out" story is vacuous.)
  T3  Under a full label permutation, out-of-fold M must lose its predictive
      power: AUC -> ~0.5.  (Otherwise the AUC is coming from something other
      than a real Z->Delta relationship.)

Run:  python3 leakage_check.py     Out: leakage_check_results.json
"""
from __future__ import annotations

import copy
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fs_common as F  # noqa: E402

SEED = 20260726
N_PERM = 10
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "leakage_check_results.json")


def permuted_copy(cells, mask, rng):
    """Return a deep copy with B permuted among the cells selected by `mask`."""
    new = [copy.deepcopy(c) for c in cells]
    idx = np.flatnonzero(mask)
    perm = rng.permutation(idx)
    vals = [new[i].labels["B"] for i in idx]
    for j, i in enumerate(perm):
        new[i].labels = dict(new[i].labels)
        new[i].labels["B"] = vals[j]
    return new


def main():
    rng = np.random.default_rng(SEED)
    out = {}
    for ds in ("cifar10c", "imagenetc"):
        cells = F.load_cells(ds)
        fam = np.array([c.corruption for c in cells])
        held = sorted(set(fam.tolist()))[0]
        for est in ("M_doc", "M_atc4", "M_gbm"):
            base, _ = F.crossfit_M(cells, lambda c: c.corruption, est, seed=SEED)
            delta = np.array([c.delta for c in cells])
            te = fam == held

            # T1: permute labels of the SCORED fold only
            c1 = permuted_copy(cells, te, rng)
            m1, _ = F.crossfit_M(c1, lambda c: c.corruption, est, seed=SEED)
            t1 = bool(np.allclose(base[te], m1[te], atol=0, rtol=0))

            # T2: permute labels of the TRAINING folds only
            c2 = permuted_copy(cells, ~te, rng)
            m2, _ = F.crossfit_M(c2, lambda c: c.corruption, est, seed=SEED)
            t2 = bool(not np.allclose(base[te], m2[te], atol=1e-9))

            # T3: full permutation -> out-of-fold AUC collapses to chance.
            # A single permutation draw is noisy (imagenetc has n=405 and only
            # 3 folds), so the test statistic is the MEAN over N_PERM draws and
            # the pass band is max(0.05, 2 standard errors).
            aucs = []
            for _ in range(N_PERM):
                c3 = permuted_copy(cells, np.ones(len(cells), bool), rng)
                m3, _ = F.crossfit_M(c3, lambda c: c.corruption, est, seed=SEED)
                d3 = np.array([c.delta for c in c3])
                ok = np.isfinite(m3)
                aucs.append(F.auc(m3[ok], (d3 > 0)[ok]))
            aucs = np.array(aucs, float)
            se = float(aucs.std(ddof=1) / np.sqrt(len(aucs)))
            band = max(0.05, 2 * se)
            auc_real = F.auc(base[np.isfinite(base)],
                             (delta > 0)[np.isfinite(base)])
            t3 = bool(abs(aucs.mean() - 0.5) < band)

            out[f"{ds}|{est}"] = dict(
                T1_scored_fold_labels_do_not_affect_M=t1,
                T2_training_fold_labels_do_affect_M=t2,
                T3_permuted_auc_mean=float(aucs.mean()),
                T3_permuted_auc_sd=float(aucs.std(ddof=1)),
                T3_n_perm=int(N_PERM), T3_pass_band=float(band),
                T3_pass=t3,
                real_auc=float(auc_real),
                all_pass=bool(t1 and t2 and t3),
            )
            print(f"{ds}|{est}: T1={t1} T2={t2} AUC_real={auc_real:.3f} "
                  f"AUC_perm={aucs.mean():.3f}+/-{aucs.std(ddof=1):.3f} "
                  f"(band {band:.3f}) -> {'PASS' if (t1 and t2 and t3) else 'FAIL'}",
                  flush=True)

    out["_verdict"] = ("PASS" if all(v["all_pass"] for k, v in out.items()
                                     if not k.startswith("_")) else "FAIL")
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", OUT, "->", out["_verdict"])


if __name__ == "__main__":
    main()
