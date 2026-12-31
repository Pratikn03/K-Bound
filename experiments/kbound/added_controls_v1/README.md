# Two added controls: random gates and tolerances

Control A compares KGA with random gates that adapt equally many cells (Table S60). Control B gives KGA a tolerance for
small losses (Table S61). Both were added after the main analyses and are exploratory. `DESIGN.md` was written before the
two quantities were computed.

| Path | Content |
|---|---|
| `run_controls.py`, `controls.py` | The analysis |
| `results.json`, `RESULTS.md`, `tables/` | The results |
| `tests/` | Tests of the two controls |

All inputs are in the repository, among them
`../replication_cifar10c_sources/colab_results/kbound_replication_results.zip`. Use the versions in
`paper/requirements-analysis-py311.txt` (Python 3.11.14). From the repository root:

```bash
python3.11 experiments/kbound/added_controls_v1/run_controls.py
```

The run takes about three minutes, writes over the result files and gives the same tables and numbers. In `results.json`
only recorded hashes of input files can differ.
