# R2 control analyses

Three controls on the saved reconciled panels. Nothing is retrained on images; all runs are
retrospective and descriptive. Results and interpretation are in `FINDINGS.md`.

| Script | Question | Result file |
|---|---|---|
| `c1_label_shuffle.py` | Does the benefit predictor's signal survive permuting the labels of the fitting and calibration cells? | `results/c1_label_shuffle.json` |
| `c2_noise_features.py` | What happens when Z is replaced by noise, or 11 noise columns are appended? | `results/c2_noise_features.json` |
| `c3_heldout_severity.py` | Does calibration transfer to a corruption severity absent from fitting and calibration (CIFAR-10-C, ImageNet-C)? | `results/c3_heldout_severity.json` |

`_common.py` holds the replay loop and metric summary shared by C1 and C2. Models, folds and data
loading are imported from `../revision_r1/e1_coverage_factorial.py` and
`../revision_r1/e8_heldout_family_reliability.py`.

Run from the repository root with `python3.11` (numpy, scipy, scikit-learn):

```
export PYTHONDONTWRITEBYTECODE=1
python3.11 experiments/kbound/revision_r2_controls/c1_label_shuffle.py
python3.11 experiments/kbound/revision_r2_controls/c2_noise_features.py
python3.11 experiments/kbound/revision_r2_controls/c3_heldout_severity.py
```

Each takes under a minute. All seeds are fixed; each design is stated in the script docstring.
