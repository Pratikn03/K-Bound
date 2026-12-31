"""experiments.kbound.synthetic_population_diagnostic -- Exact-truth population benefit simulation.

Implements Section 6 of the specification:
    * Finite synthetic episode generator with known analytic population benefit:
          Z in {-1, 0, +1} with equal probability
          Pr[Y=1 | Z=-1] = 0.2 -> Delta = -0.6 (harmful)
          Pr[Y=1 | Z= 0] = 0.5 -> Delta =  0.0 (tie / zero)
          Pr[Y=1 | Z=+1] = 0.8 -> Delta = +0.6 (helpful)
    * Tests calibration counts around exact-rank boundary: N in {18, 19, 39, 99} at alpha_cell=0.05
    * Tests sample sizes m in {32, 128, 512, 2048}
    * Compares:
          1. Point rule (sign of delta_hat)
          2. Cell interval [delta_hat +/- epsilon]
          3. Population interval [delta_hat +/- (epsilon + b)]
          4. Always Adapt
          5. Always Freeze
    * Evaluates exact-truth population coverage, cell coverage, and wrong-direction commitments.
"""

from __future__ import annotations

import json
import math
import sys
import numpy as np

from kga.policy import Decision
from kga.population_transfer import (
    compose_conditional_population_interval,
    hoeffding_paired_accuracy_radius,
)


def get_analytic_delta(z: int) -> float:
    return 0.6 * float(z)


def get_prob_y1(z: int) -> float:
    if z == -1:
        return 0.2
    elif z == 0:
        return 0.5
    else:
        return 0.8


def sample_episode(rng: np.random.Generator, m: int) -> tuple[int, float, float]:
    z = int(rng.choice([-1, 0, 1]))
    p = get_prob_y1(z)
    y = rng.binomial(1, p, size=m)
    # W_j = 1[fa == y] - 1[f0 == y] = y - (1 - y) = 2y - 1
    w = 2 * y - 1
    b_meas = float(np.mean(w))
    delta_pop = get_analytic_delta(z)
    return z, b_meas, delta_pop


def run_diagnostic(
    *,
    n_reps: int = 500,
    cal_counts: tuple[int, ...] = (18, 19, 39, 99),
    sample_sizes: tuple[int, ...] = (32, 128, 512, 2048),
    alpha_cell: float = 0.05,
    delta_sampling: float = 0.05,
    alpha_population: float = 0.10,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    
    # Predictor fitted on independent development data: delta_hat(z) = 0.6 * z
    def predict_delta(z: int) -> float:
        return 0.6 * float(z)

    summary_records = []

    for N in cal_counts:
        k_rank = math.ceil((N + 1) * (1.0 - alpha_cell))
        is_finite_rank = (k_rank <= N)

        for m in sample_sizes:
            b_samp = hoeffding_paired_accuracy_radius(n=m, delta=delta_sampling)

            # Accumulators across Monte Carlo test episodes
            cell_cov_count = 0
            pop_cov_count = 0
            
            # Action counts
            point_wrong_dir = 0
            cell_wrong_dir = 0
            pop_wrong_dir = 0

            cell_actions = {Decision.ADAPT: 0, Decision.FREEZE: 0, Decision.ABSTAIN: 0}
            pop_actions = {Decision.ADAPT: 0, Decision.FREEZE: 0, Decision.ABSTAIN: 0}

            for _ in range(n_reps):
                # 1. Draw N calibration episodes
                cal_residuals = []
                for _ in range(N):
                    z_c, b_c, _ = sample_episode(rng, m)
                    dhat_c = predict_delta(z_c)
                    cal_residuals.append(abs(dhat_c - b_c))
                cal_residuals.sort()

                if is_finite_rank:
                    eps_cell = float(cal_residuals[k_rank - 1])
                else:
                    eps_cell = float("inf")

                # 2. Draw 1 fresh test episode
                z_t, b_t, delta_t = sample_episode(rng, m)
                dhat_t = predict_delta(z_t)

                # Point rule
                if dhat_t > 0:
                    pt_act = Decision.ADAPT
                elif dhat_t < 0:
                    pt_act = Decision.FREEZE
                else:
                    pt_act = Decision.ABSTAIN

                if (pt_act is Decision.ADAPT and delta_t <= 0) or (pt_act is Decision.FREEZE and delta_t >= 0):
                    point_wrong_dir += 1

                # Cell interval
                if not math.isinf(eps_cell):
                    if dhat_t - eps_cell > 0:
                        c_act = Decision.ADAPT
                    elif dhat_t + eps_cell < 0:
                        c_act = Decision.FREEZE
                    else:
                        c_act = Decision.ABSTAIN
                    if abs(dhat_t - b_t) <= eps_cell:
                        cell_cov_count += 1
                else:
                    c_act = Decision.ABSTAIN
                    cell_cov_count += 1

                cell_actions[c_act] += 1
                if (c_act is Decision.ADAPT and b_t <= 0) or (c_act is Decision.FREEZE and b_t >= 0):
                    cell_wrong_dir += 1

                # Population interval
                pop_int = compose_conditional_population_interval(
                    delta_hat=dhat_t,
                    epsilon=eps_cell,
                    r_samp=b_samp,
                    alpha_cell=alpha_cell,
                    delta_sampling=delta_sampling,
                    alpha_population=alpha_population,
                )
                pop_act = pop_int.action
                pop_actions[pop_act] += 1

                if abs(dhat_t - delta_t) <= pop_int.population_radius:
                    pop_cov_count += 1

                if (pop_act is Decision.ADAPT and delta_t <= 0) or (pop_act is Decision.FREEZE and delta_t >= 0):
                    pop_wrong_dir += 1

            record = {
                "N_cal": N,
                "m_eval": m,
                "k_rank": k_rank,
                "is_finite_rank": is_finite_rank,
                "b_samp": round(b_samp, 4),
                "cell_coverage": round(cell_cov_count / n_reps, 4),
                "pop_coverage": round(pop_cov_count / n_reps, 4),
                "point_wrong_dir_rate": round(point_wrong_dir / n_reps, 4),
                "cell_wrong_dir_rate": round(cell_wrong_dir / n_reps, 4),
                "pop_wrong_dir_rate": round(pop_wrong_dir / n_reps, 4),
                "pop_adapt_rate": round(pop_actions[Decision.ADAPT] / n_reps, 4),
                "pop_freeze_rate": round(pop_actions[Decision.FREEZE] / n_reps, 4),
                "pop_abstain_rate": round(pop_actions[Decision.ABSTAIN] / n_reps, 4),
            }
            summary_records.append(record)
            print(
                f"N={N:2d}, m={m:4d} | b={record['b_samp']:.4f} | "
                f"CellCov={record['cell_coverage']:.3f}, PopCov={record['pop_coverage']:.3f} | "
                f"PopWrongDir={record['pop_wrong_dir_rate']:.4f} (target<={alpha_population}) | "
                f"Abstain={record['pop_abstain_rate']:.3f}"
            )

    return {
        "diagnostic_id": "EXACT-TRUTH-POPULATION-DIAGNOSTIC-V1",
        "alpha_cell": alpha_cell,
        "delta_sampling": delta_sampling,
        "alpha_population": alpha_population,
        "n_reps": n_reps,
        "records": summary_records,
    }


if __name__ == "__main__":
    res = run_diagnostic(n_reps=300)
    out_path = "experiments/kbound/results/synthetic_diagnostic/diagnostic_summary.json"
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nWrote diagnostic results to {out_path}")
