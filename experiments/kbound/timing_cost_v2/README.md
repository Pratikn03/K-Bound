# End-to-end time and memory of four policies

Each policy (always freeze, always adapt, KGA, AETTA) is timed as one complete run from the unlabeled stream to the
served predictions. Supplement Table S118 reports the medians. The earlier measurement by stages is in
`../timing_cost_v1/`.

| Path | Content |
|---|---|
| `run_end_to_end.py` | The measurement |
| `results/end_to_end.json` | All readings, device, versions and settings |
| `make_table.py` | Writes the table from the readings |
| `results/tab_end_to_end.tex` | The table |

The table can be made again without a GPU, from the repository root:

```bash
python3.11 experiments/kbound/timing_cost_v2/make_table.py
```

The measurement needs a GPU, CIFAR-10-C and the weights of the original source model at the path given in
`../timing_cost_v1/README.md`. Times depend on the machine and cannot be reproduced exactly.
