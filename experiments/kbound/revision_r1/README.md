# Additional analyses

Twelve analyses that qualify the main results. All use saved records or simulation;
nothing is retrained. Runs on opened benchmark records are retrospective and descriptive.

| Script | Question | Result file |
|---|---|---|
| `e1_coverage_factorial.py 10` | How much of the CIFAR-10-C coverage drop comes from holding out whole corruption types? | `e1_coverage_factorial.json` |
| `e2_fixed_margin.py` | How does a constant margin compare with calibrated radii on identical predictions? | `e2_fixed_margin.json` |
| `e3_cct20_calibration.py BUNDLE` | How were CCT-20 residuals aggregated, and what coverage resulted? | `e3_cct20_calibration.json` |
| `e4_small_benefit.py` | How often do point and interval rules err at small nonzero benefits? | `e4_small_benefit.json` |
| `e5_sampled_frontier.py BUNDLE` | What does the sampled frontier gate do on synthetic data and on CCT-20? | `e5_sampled_frontier.json` |
| `e6_beta_sweep.py` | How does the declared budget beta change the frontier's regions on CCT-20? (reads e5 output) | `e6_beta_sweep.json` |
| `e7_frontier_vs_kga.py` | How do the frontier gate and KGA compare on the same simulated worlds? | `e7_frontier_vs_kga.json` |
| `e8_heldout_family_reliability.py` | Coverage and decision errors per held-out corruption type, with bootstrap intervals | `e8_heldout_family_reliability.json` |
| `e9_matched_exposure_cost.py` | KGA against the point rule at equal exposure and under different harm weights | `e9_matched_exposure_cost.json` |
| `e10_natural_heldout.py` | Natural shift: KGA on Office-Home (all 14 candidates) and Camelyon17 with held-out domains and hospital groups | `e10_natural_heldout.json` |
| `e11_frontier_real_grid.py` | The population frontier rule on the real CIFAR-10-C grid with a declared beta, against KGA | `e11_frontier_real_grid.json` |
| `e12_heldout_checkpoint.py` | KGA scored on an independently trained source model absent from fitting and calibration | `e12_heldout_checkpoint.json` |

`BUNDLE` is the extracted public CCT-20 evidence bundle (the directory with `manifest.json`).
`make_tables.py [OUTDIR]` writes the LaTeX tables from the JSON files.

Run from the repository root with numpy 2.4.4, scipy 1.17.1 and scikit-learn 1.8.0.
`e1` takes a few minutes on four cores; the others take under a minute.

Gradient-boosting predictions differ slightly between platforms. The published panel was
produced on macOS/arm64 and these results on Linux/x86-64, where action counts differ from
the published ones by one to three cells per CIFAR-10-C candidate.

## Rerun check (macOS/arm64, 27 December 2026)

Seven scripts were rerun from the repository root with numpy 2.3.5, scipy 1.17.1 and
scikit-learn 1.9.0 (not the pinned versions above). The committed result files are the
Linux runs that the manuscript reports; the rerun outputs were not committed.

- `e4` and `e7` (simulations) reproduced every value exactly.
- `e11`: the frontier rule under the declared budget reproduced exactly (485, 542 and 475
  ADAPT decisions, no wrong decision). KGA action counts differed by one to three cells.
- `e12`: the primary assignment reproduced (46 ADAPT, 0 FREEZE, inclusion 92.6%).
- `e2` and `e9`: action counts differed by up to eight cells per rule.
- `e10`: Office-Home validation-to-test gave 66/58/366 against 67/58/365, and inclusion
  90.2% against 90.8%. Camelyon17 held-out inclusion was 53.7%, 43.5% and 26.9% against
  56.5%, 35.2% and 27.8%. These small panels are sensitive to platform and library version.
- `e1`, `e3`, `e5`, `e6` and `e8` were not rerun here.
