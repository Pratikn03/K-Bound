#!/usr/bin/env python3
"""
adversarial_stability_probes.py -- two small adversarial probes that support the
caveats added to the paper by the adversarial checker.

P1  GBM SEED STABILITY.  beta_sweep.py fixes the GradientBoostingRegressor's
    random_state to the run seed.  How much of the published GBM row is that
    seed?  Re-derive the headline quantities under five different random_states.
    Writes adversarial_gbm_seed_stability.json.

P2  "SHARE OF CEILING" NULL.  decision_value.py reports
    yield / Pr(|Delta| > eps) and reads a value near 1 as "the certificate
    commits on nearly everything committable".  Because Delta_hat and Delta have
    nearly the same marginal spread, that ratio is close to 1 for ANY estimator
    with the right marginal.  Probe: replace Delta_hat by Delta + a RESHUFFLED
    residual -- same marginals, per-cell pairing destroyed -- and recompute.
    Writes adversarial_share_of_ceiling_probe.json.

Run:  python3 adversarial_stability_probes.py
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fs_common as F  # noqa: E402
import beta_sweep as BS  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
GBM_SEEDS = (20260726, 1, 7, 777, 12345)   # 20260726 is the published one
N_SHUFFLE = 200
PROBE_SEED = 0


def p1_gbm_seed_stability():
    out = {"_doc": "GBM random_state sensitivity of the published Table-3 GBM rows",
           "gbm_seeds": list(GBM_SEEDS), "published_seed": 20260726}
    for ds in ("cifar10c", "imagenetc"):
        cells = F.load_cells(ds)
        delta = np.array([c.delta for c in cells])
        dev0 = np.array([BS.is_source_like(c) for c in cells])
        for sp in ("loco", "srclike"):
            rows = []
            for s in GBM_SEEDS:
                if sp == "loco":
                    M, _ = F.crossfit_M(cells, lambda c: c.corruption, "M_gbm", seed=s)
                    tgt = np.isfinite(M)
                else:
                    M, tgt, _ = F.holdout_M(cells, BS.is_source_like, "M_gbm", seed=s)
                    tgt = tgt & np.isfinite(M)
                dev = dev0 & np.isfinite(M)
                bh = BS.derive_beta(M, delta, dev)["beta_hat_q90"]
                ob = BS.crux(M[tgt], delta[tgt], bh)["outside_band"]
                dv = BS.drift_validity(M, delta, tgt, bh)
                bsm = BS.beta_sound_min(M[tgt], delta[tgt])["beta_sound_min"]
                rows.append(dict(
                    gbm_seed=int(s), beta_hat=bh, beta_sound_min=bsm,
                    ratio=bsm / bh if bh > 0 else None,
                    yield_=ob["frac_of_cells"], n_commit=ob["n"],
                    commit_err=(1 - ob["sign_match_rate"]) if ob["n"] else None,
                    coverage=dv["coverage_of_declared_class"]))
            key = f"{ds}|{sp}|M_gbm"
            fin = lambda k: [r[k] for r in rows if r[k] is not None]  # noqa: E731
            out[key] = dict(per_seed=rows, span={
                k: [float(min(fin(k))), float(max(fin(k)))]
                for k in ("beta_hat", "ratio", "yield_", "commit_err", "coverage")
                if fin(k)})
            print(f"  P1 {key}: beta_hat {out[key]['span']['beta_hat']} "
                  f"coverage {out[key]['span']['coverage']}", flush=True)
    with open(os.path.join(HERE, "adversarial_gbm_seed_stability.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)


def p2_share_of_ceiling_null():
    rng = np.random.default_rng(PROBE_SEED)
    out = {"_doc": ("share-of-ceiling = yield / Pr(|Delta|>eps). Null: replace "
                    "b_hat by Delta + a reshuffled residual (same marginals, no "
                    "per-cell pairing). A share near the null carries no "
                    "information about WHICH cells the certificate commits on."),
           "n_shuffle": N_SHUFFLE, "seed": PROBE_SEED}
    for name, pat in (
        ("cifar10c", os.path.join(F.REPO, "experiments/kbound/results/"
                                  "stress_grid_multiseed_v1/seed*/"
                                  "per_condition_cifar10c_*.json")),
        ("imagenetc", os.path.join(F.REPO, "experiments/kbound/results/"
                                   "win_hunt_v5_imagenetc_ms/pooled_5seed/"
                                   "per_condition_imagenetc_*.json")),
    ):
        recs = []
        for p in sorted(glob.glob(pat)):
            recs += json.load(open(p))["records"]
        B = np.array([r["B"] for r in recs], float)
        bh = np.array([r["b_hat"] for r in recs], float)
        e = np.array([r["eps_conformal"] for r in recs], float)
        resid = bh - B
        ceiling = float(np.mean(np.abs(B) > e))
        real = float(np.mean((bh - e > 0) | (bh + e < 0))) / ceiling
        sh = [float(np.mean(((B + rng.permutation(resid)) - e > 0)
                            | ((B + rng.permutation(resid)) + e < 0))) / ceiling
              for _ in range(N_SHUFFLE)]
        out[name] = dict(n=len(recs), r_bhat_B=float(np.corrcoef(bh, B)[0, 1]),
                         ceiling=ceiling, real_share=real,
                         null_share_mean=float(np.mean(sh)),
                         null_share_sd=float(np.std(sh)))
        print(f"  P2 {name}: real share {real:.3f} vs null "
              f"{np.mean(sh):.3f} +/- {np.std(sh):.3f}", flush=True)
    with open(os.path.join(HERE, "adversarial_share_of_ceiling_probe.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)


if __name__ == "__main__":
    print("[P1] GBM seed stability")
    p1_gbm_seed_stability()
    print("[P2] share-of-ceiling null")
    p2_share_of_ceiling_null()
    print("done")
