# Points of main Figure 5

`make_mixture_curve.py` computes the regret of KGA and of the fixed policies on constructed streams with a varying
fraction of harmful cells. It reads the recomputed main panel in `../main_panel_corrected_v1/panel/raw/` and writes
`mixture_curve.json`. From the repository root, in a few seconds:

```bash
python3.11 experiments/kbound/figure_mixture_v2/make_mixture_curve.py
```
