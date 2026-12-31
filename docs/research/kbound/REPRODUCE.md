# Reproducing the results of K-Bound

This guide has three parts: the software checks, the analyses of the revised paper, and the runs of the earlier
release. All commands start from the root of the repository. Table numbers are those of
[`paper/TABLE_MAP.md`](../../../paper/TABLE_MAP.md).

## 1. Software checks

```bash
git clone --recurse-submodules https://github.com/Pratikn03/K-Bound.git
cd K-Bound
python3 -m venv .venv && source .venv/bin/activate
pip install -e . pytest
```

| Command | What it checks | Time |
|---|---|---|
| `python -m pytest tests/test_kga_package.py -q` | the package `kga` | seconds |
| `bash scripts/smoke_kbound.sh` | a short run on synthetic data; prints `SMOKE PASS` | seconds |
| `python paper/check_tables.py` | the table files of the paper against the generated tables | seconds |
| `python -m pytest tests -q` | the full test suite | about 5 minutes |

The full suite needs the packages in `requirements-research.txt`. A test skips with a reason if an optional package, a
Git submodule, a data set or the Git history is missing. Two tests replay saved decisions exactly and run only with
scikit-learn 1.8.

The validators of the theory scripts need only NumPy and SciPy:

```bash
for v in experiments/kbound/theory_validation/val_thm*.py; do python "$v" || break; done
```

They write their results next to the scripts. With other library versions some saved values change in the last digits
(relative differences of about 1e-16). `git checkout -- experiments/kbound/theory_validation` restores the
saved files.

The Lean proofs use the toolchain `v4.29.1`, named in [`formal/lean-toolchain`](formal/lean-toolchain). The build
downloads Mathlib and takes much longer than the other checks:

```bash
cd docs/research/kbound/formal
lake exe cache get
bash build.sh
python3 formal_audit.py --build --strict-core
```

The audit covers 238 registered declarations. [`formal/README.md`](formal/README.md) states their scope.

## 2. Analyses of the revised paper

[`paper/REPLICATE.md`](../../../paper/REPLICATE.md) lists each study with its command, its software versions, the release
file it needs, and the parts that need a GPU and a data set. [`paper/TABLE_MAP.md`](../../../paper/TABLE_MAP.md) names
the result file and the script behind each table.

## 3. Runs of the earlier release

The runners of the earlier release are in [`scripts/`](scripts/). They need a GPU and the data sets described in
[DATA.md](../../../DATA.md):

- `cifar_tent_mps_v2.py`: CIFAR-10-C, CIFAR-10.1 and ImageNet-C grids;
- `pacs_vlcs_runner.py`: PACS;
- `experiments/kbound/wilds/run_*.py`: Camelyon17, iWildCam, RxRx1 and ImageNet-R;
- `experiments/kbound/officehome/run_officehome_kbound.py`: Office-Home.

The controlled comparison of the population frontier with the decision rule needs no data:

```bash
python docs/research/kbound/scripts/run_frontier_kga_bridge.py
```

It writes `experiments/kbound/results/frontier_kga_bridge_v1/` again. `audit_natural_target_provenance.py`, which the
continuous integration also runs, writes over a dated record: the saved
`experiments/kbound/results/natural_target_provenance_v1/NATURAL_TARGET_PROVENANCE_AUDIT.json` lists the 82 Camelyon17
artifacts of the earlier release, of which 69 are in this repository.

`docs/research/kbound/runbooks/release_candidate.sh` built the release of September 2026. It needs interpreters and
evidence archives of that release and cannot be run from a clone alone.

### Environments of the earlier runs

The runs with several stream seeds were not made under one environment. The spread over seeds therefore also contains
differences between software versions and is not an estimate of the variance over seeds alone.

| Grid | Seeds | Python | PyTorch | NumPy |
|---|---|---|---|---|
| CIFAR-10-C | 0 | 3.12.13 | 2.5.1 | 2.4.6 |
| CIFAR-10-C | 1 to 4 | 3.14.3 | 2.12.0 | 2.4.4 |
| ImageNet-C | 0 | 3.12.13 | 2.5.1 | 2.4.6 |
| ImageNet-C | 1 to 4 | 3.9.23 | 2.8.0 | 2.0.2 |

- Seed 0 of ImageNet-C was also run without the options `--severities 1 3 5` and `--max-images 4000` that the other
  seeds used.
- The run manifests do not record the version of scikit-learn. The boosted-tree fits, and with them single decisions
  near a threshold, depend on it.
- For the revised paper the main CIFAR-10-C panel was computed again under one PyTorch version. The records are in
  `experiments/kbound/main_panel_corrected_v1/`.

### Protocols

The protocols fixed before the runs are in `research_lock/`. They are internal and were not publicly pre-registered.
