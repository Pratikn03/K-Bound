"""Arithmetic behind the numbers of notes/poem.md, section 5.

It runs only the published betting rule of POEM on made-up numbers u_1, u_2, ... in [0, 1]. No model, no image,
no result of any run. It answers: how fast can the betting variable and the wealth grow on streams as short as
ours (32, 64 and 800 samples), and what happens to the false-alarm rate when a short stream is replayed.

The betting rule is our own writing of Eq. (4) and Eq. (11) to (14) of the POEM paper (NeurIPS 2024), with the
paper's constants D = 1.8 and gamma = 1 / (8 * sqrt(3)). As in the authors' public code, the first sample makes
no update.

  python3 poem_monitor_arithmetic.py
"""
import math

import numpy as np

D = 1.8
GAMMA = 1.0 / (8.0 * math.sqrt(3.0))
ALARM = 100.0                      # 1 / alpha with alpha = 0.01, the example of the paper's Appendix D


def monitor(u, first_sample_updates=False):
    """Betting variable before each sample, and the wealth after each sample."""
    eps, wealth, sum_sq = 0.0, 1.0, 0.0
    eps_used, wealths = [], []
    for j, uj in enumerate(u):
        v = uj - 0.5
        eps_used.append(eps)
        wealth *= 1.0 + eps * v                                  # Eq. (4)
        wealths.append(wealth)
        if j == 0 and not first_sample_updates:
            continue
        e = D * (1.0 if v > 0 else -1.0 if v < 0 else 0.0)        # Eq. (11)
        grad = 0.0 if (e * eps > 0 and abs(eps) > D) else -v / (1.0 + eps * v)      # Eq. (13)
        if grad != 0.0:
            sum_sq += grad * grad
            eps = eps - GAMMA * grad / math.sqrt(sum_sq)          # Eq. (14)
    return np.array(eps_used), np.array(wealths), eps


def first_alarm(wealths):
    hit = np.nonzero(wealths >= ALARM)[0]
    return int(hit[0]) + 1 if len(hit) else None


def constant_streams():
    print("1. Every sample has the same u (the strongest case is u = 1: every test entropy is above all source entropies)")
    print("   u     eps after 32 / 64 / 100 / 800     wealth after 32 / 64 / 800        first sample with wealth >= 100")
    for u in (1.0, 0.9, 0.8, 0.7, 0.6, 0.0):
        eps_used, w, _ = monitor([u] * 800)
        e = [eps_used[n - 1] for n in (32, 64, 100, 800)]
        print(f"   {u:.1f}   {e[0]:+.3f} / {e[1]:+.3f} / {e[2]:+.3f} / {e[3]:+.3f}        "
              f"{w[31]:.3g} / {w[63]:.3g} / {w[799]:.3g}        {first_alarm(w)}")
    print("   Largest shift of the target: |Q(u) - u| is at most eps / 8 (at u = 0.5).")


def null_streams(rng, reps=20000):
    print("2. No shift: u is uniform on [0, 1], independent from sample to sample")
    for n in (32, 64, 800):
        alarms, last = 0, []
        for _ in range(reps):
            _, w, eps = monitor(rng.random(n))
            alarms += w.max() >= ALARM
            last.append(abs(eps))
        print(f"   n = {n:3d}: share of streams with an alarm {alarms / reps:.4f}; |eps| at the end: "
              f"median {np.median(last):.3f}, 95th percentile {np.percentile(last, 95):.3f}")


def replayed_null_streams(rng, reps=5000):
    print("3. No shift, but the same samples are shown again and again (a fixed model, so each u repeats)")
    for n, passes in ((32, 10), (32, 50), (64, 10), (64, 50), (800, 10), (800, 50)):
        alarms = 0
        for _ in range(reps if n < 800 else reps // 10):
            _, w, _ = monitor(np.tile(rng.random(n), passes))
            alarms += w.max() >= ALARM
        print(f"   {n:3d} samples x {passes:2d} passes: share of streams with an alarm "
              f"{alarms / (reps if n < 800 else reps // 10):.3f}")
    print("   Without replay the share is at most 0.01 by Ville's inequality.")


if __name__ == "__main__":
    print(f"D = {D}, gamma = {GAMMA:.4f}, alarm at wealth >= {ALARM:.0f}; eps stays within +/- {D + GAMMA:.3f} (Lemma 1)")
    constant_streams()
    rng = np.random.default_rng(20261228)
    null_streams(rng)
    replayed_null_streams(rng)
