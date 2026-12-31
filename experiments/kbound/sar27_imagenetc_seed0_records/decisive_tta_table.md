# Decisive deep-TTA results (KGA vs trivial policies)

_generated 2026-09-11 08:01, alpha=0.1, device=mps_

Regret vs oracle (lower is better). KGA should be <= BOTH always-adapt and always-freeze on a mixed stream.

| benchmark | method | harmful% | always-adapt | always-freeze | **K-Bound** | oracle acc | beats both? | p* |
|---|---|--:|--:|--:|--:|--:|:--:|--:|
| imagenetc | sar | 0% | 0.0000 | 0.0366 | **0.0024** | 0.434 | no | - |
