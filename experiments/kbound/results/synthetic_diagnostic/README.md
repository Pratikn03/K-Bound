# Simulations with an exact and with a fitted benefit predictor

`diagnostic_summary.json` is behind Table S3 and `nonoracle_diagnostic_summary.json` behind Table S2. No input data are
needed. Start the scripts from the repository root; each writes over its result file:

```bash
python3.11 -m experiments.kbound.synthetic_population_diagnostic
python3.11 -m experiments.kbound.nonoracle_population_diagnostic
```

They take about 6 and 20 seconds. The first gives the saved file again. In the second, 7 of 213 values differ by 0.001
with NumPy 2.3.5 and SciPy 1.17.1; the versions of the saved run were not recorded.
