# Beta sweep and beta-estimability rerun on the current panels (27 December 2026)

The scripts are those of the parent folder. The only change is in `fs_common.py`: the
inputs are `results/reconciled_panels_v1/source/{cifar10c,imagenetc}` (the panels the
current manuscript uses) in place of `stress_grid_multiseed_v1` and
`win_hunt_v5_imagenetc_ms`. ImageNet-C records are the same in both. The CIFAR-10-C
panels differ in their SAR records only: all five SAR stream seeds were rerun under one pinned
software stack after the archived seed 0 could not be reproduced. Seed 0 changed materially
(53% non-beneficial cells before, 12% after); seeds 1-4 are essentially unchanged.

Run order: `python beta_sweep.py` (about 100 s), `python summarize.py`, then in
`beta_estimability/`: `python episode_beta.py` (about 12 min), `python compare_to_sweep.py`,
`python make_tables.py`, `python theory_selfcheck.py`. numpy, scipy, scikit-learn.

Before this rerun the original scripts were rerun on the older panels on this machine.
Every non-GBM quantity reproduced exactly; GBM-based quantities differ slightly by platform.

## Beta declared from development cells (CIFAR-10-C, ten split/estimator pairs)

| Quantity | Older panels (as in Supplement S2.11) | Current panels |
|---|---|---|
| Declared beta too small by a factor of | 1.4 to 49.9 | 1.3 to 6.5 |
| Cells violating the declared class | 24.4% to 72.6% | 25.6% to 68.1% |
| Wrong-sign commitments | 0.37% to 16.59% | 0.14% to 16.53% |

The factors of 15 to 50 do not recur on the current panel, whose only difference is the SAR rerun.

## Beta estimated from past labelled deployments (episode-conformal, nominal 0.90)

Coverage on CIFAR-10-C, ATC-style margin / GBM margin:

| What differs between history and deployment | Older panels | Current panels |
|---|---|---|
| Nothing (random split) | 0.912 / 0.905 | 0.903 / 0.907 |
| Fitting seed | 0.890 / 0.875 | 0.899 / 0.897 |
| Class-balance protocol | 0.897 / 0.877 | 0.894 / 0.876 |
| Batch size | 0.897 / 0.862 | 0.898 / 0.882 |
| Adaptation method | 0.864 / 0.804 | 0.880 / 0.848 |
| Corruption family | 0.866 / 0.626 | 0.775 / 0.613 |
| Adaptation strength | 0.768 / 0.721 | 0.819 / 0.736 |
| Corruption severity | 0.595 / 0.454 | 0.316 / 0.488 |

With fewer than nine logged deployments no finite budget exists at alpha = 0.10; with
nine or more, mean coverage was 0.90 to 0.93 (K-sweep, both panels). Weighted conformal
restored coverage on held-out severity (1.000) but left no commitments (yield 0.000).
The label-free separability score correlated with realised coverage at r = -0.36.
