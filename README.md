# K-Bound: An Exact Frontier for When Label-Free Test-Time Adaptation Is Knowable

**Suboh Alkhushayni<sup>1,*</sup>, Pratik Niroula<sup>2</sup>, Du'a Al-zaleq<sup>3</sup>, Ali Al-yousef<sup>1</sup>**

<sup>1</sup> Department of Information Systems, Faculty of Information Technology and Computer Sciences, Yarmouk University, Irbid, Jordan<br>
<sup>2</sup> Department of Computer Information Science, Minnesota State University, Mankato, MN, USA<br>
<sup>3</sup> Department of Computer Engineering, Faculty of Engineering, Al-Balqa Applied University, Al-Salt, Jordan<br>
<sup>*</sup> Corresponding author

Manuscript submitted to *AI* (MDPI); under revision. The revised manuscript is in [`paper/`](paper/).

[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![Lean 4](https://img.shields.io/badge/Lean_4-238_checked_declarations-purple.svg)](docs/research/kbound/formal/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**K-Bound** studies a decision that comes before committing a test-time adaptation (TTA) update: **When target labels are unavailable, does the available evidence support adaptation, freezing, or abstention?** Its population result is class-dependent; its practical interval rule requires a justified coverage premise.

## Revised manuscript (December 2026)

The folder [`paper/`](paper/) holds the revised manuscript and its Supplementary Materials as clean and
highlighted PDFs. The LaTeX source of both documents, with the figures and the reference file, is in
[`paper/source/`](paper/source/); each of its two folders has a short build note. With them are a [table map](paper/TABLE_MAP.md) that names the result files and scripts
behind each of the 132 tables, the table files of the supplement, and
[`check_tables.py`](paper/check_tables.py), which compares their numbers with the generated tables in this
repository.

The records added for the revision are under `experiments/kbound/`:

| Folder | Content |
|---|---|
| `cifar100c_second_benchmark/` | Second benchmark on CIFAR-100-C, with its plan and analysis |
| `natural_imagenet_r/` | Study on ImageNet-R |
| `replication_cifar10c_sources/` | Main panel repeated on two further source models |
| `published_baselines_cifar10c/` | Comparison with published accuracy estimators |
| `rerun_cifar10c_15types/` | Grid of 15 corruption types |
| `main_panel_corrected_v1/` | Recomputed main CIFAR-10-C panel and the results built on it (see its README) |
| `officehome_recomputed_v1/` | Recomputed Office-Home records |

Result files of the earlier release remain under their old paths. Where a number of the revised paper
depends on a recomputed panel, the table map names the recomputed file. The weights of the three CIFAR-10
source models are in `experiments/kbound/replication_cifar10c_sources/checkpoints/`, and the raw records of the
replication and of the comparison with published methods are unpacked in their `colab_results/unpacked/`
folders; those of the CIFAR-100-C run are in `experiments/kbound/cifar100c_second_benchmark/colab_results/unpacked/`.
The per-image predictions of the CIFAR-100-C run with its two trained models (two archives of 798 MB and 658 MB) are
too large for Git; they are attached to the release
[`kbound-revision-r1-data`](https://github.com/Pratikn03/K-Bound/releases/tag/kbound-revision-r1-data), together with
the upload bundles of the CIFAR-10-C runs. [`paper/REPLICATE.md`](paper/REPLICATE.md) says, for each study, what can be
rebuilt from this repository and which release file is needed.
Data sets are not part of this repository; [DATA.md](DATA.md) says where to obtain them.

## Earlier release (September 2026)

The [release of 23 September 2026](https://github.com/Pratikn03/K-Bound/releases/tag/kbound-frozen-2026-09-23)
holds an earlier version of the manuscript with its source and evidence archives and SHA-256 lists. Its
evidence archive contains the files under `output/next_phase/`, which are not in Git. The LaTeX sources in
`docs/research/kbound/` belong to earlier versions. How to obtain the data sets is described in
[DATA.md](DATA.md).

## Overview

Standard test-time adaptation algorithms (e.g., Tent, EATA, SAR) continuously update model parameters on unlabeled incoming data. However, under severe or unexpected domain shifts, adaptation can lower accuracy without any visible sign, below that of the frozen model.

The repository contains two related but distinct decision rules. They use
different inputs and assumptions; the population rule is not a first stage that
feeds the empirical rule.

1. **K-Bound Theory (Population Frontier)**: Gives a strict-commitment frontier ($|M| > \beta$) over a declared disagreement-conditional calibration-residual class. The residual $\gamma$ is not automatically distribution drift. When $|M| \le \beta$, abstention is the maximal sound three-way action under the stated rich binary model.
2. **KGA — Knowability-Guided Adaptation (Empirical Certificate)**: A frozen estimator maps schema-bound, label-free deployment evidence to a predicted evaluation-cell benefit $\hat{\Delta}$ and a residual radius $\varepsilon$. KGA adapts only when $\hat{\Delta} - \varepsilon > 0$. The bound $FA_u \le \alpha$ concerns the scalar target covered by that interval; coverage of an observed cell outcome does not automatically cover population benefit or repeated deployment.

```mermaid
graph LR
    A["Declared population model: M, β"] --> B["K-Bound frontier: ADAPT / FREEZE / ABSTAIN"]
    C["Frozen estimator + label-free evidence Z"] --> D["KGA certificate: Δ̂ ± ε"]
    D --> E["Empirical decision: ADAPT / FREEZE / ABSTAIN"]
```

## What the package does

* **Conditional error control.** The probability of a false adaptation is at most $\alpha$ when the stated one-sided or split-conformal coverage premise holds. The premise is an assumption; the paper reports where it failed.
* **Machine-checked statements.** The Lean kernel checks 238 named declarations (70 finite or algebraic, 168 on the measurable layer) under explicit assumptions. This is not a count of theorems of the paper.
* **Candidate-adapter interface.** The decision layer has integrations for Tent, EATA and SAR. Each adapter needs its own fixed configuration, benefit calibration and validation.

## Installation

```bash
# Clone the repository with its submodules
git clone --recurse-submodules https://github.com/Pratikn03/K-Bound.git
cd K-Bound

# Create virtual environment & install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

The submodules under `external/` hold the published code of Tent, SAR and POEM. The package works without them; the
tests that need them are skipped if they are missing. `git submodule update --init` fetches them later.

## Checking the installation

Run these commands from the root of the repository.

```bash
pip install pytest
python -m pytest tests/test_kga_package.py -q     # tests of the package
bash scripts/smoke_kbound.sh                      # short end-to-end run on synthetic data
python paper/check_tables.py                      # tables of the paper against the generated tables
python -m pytest tests -q                         # full test suite, about five minutes
```

The full suite also needs the packages in `requirements-research.txt`. Tests skip with a reason if an optional
package, a submodule, a data set or the full Git history is missing. How to rerun the analyses of the paper is
described in [`paper/REPLICATE.md`](paper/REPLICATE.md).

## Quickstart

This synthetic example fits and calibrates the benefit estimator on labelled
development units. At deployment, only schema-bound evidence from model scores
is passed to the frozen estimator; no deployment labels are used.
It demonstrates the software interface, not a transfer-coverage result.

```python
import hashlib
import numpy as np
from kga import EVIDENCE_FEATURE_NAMES, KGA, fit_frozen_linear_benefit_estimator

rng = np.random.default_rng(0)
kga = KGA(alpha=0.10)
protocol_sha = hashlib.sha256(b"locked-demo-protocol").hexdigest()

# Before deployment: fit and calibrate on separate labelled development units.
x_fit = rng.normal(size=(80, len(EVIDENCE_FEATURE_NAMES)))
y_fit = 0.15 * x_fit[:, 0] - 0.10 * x_fit[:, 1]
x_cal = rng.normal(size=(40, len(EVIDENCE_FEATURE_NAMES)))
y_cal = 0.15 * x_cal[:, 0] - 0.10 * x_cal[:, 1]
estimator = fit_frozen_linear_benefit_estimator(
    x_fit, y_fit, x_cal, y_cal,
    feature_names=EVIDENCE_FEATURE_NAMES,
    evidence_schema_version="kga-generic-score-evidence/1",
    protocol_sha256=protocol_sha,
)

# Deployment: build label-free evidence Z and enforce the locked schema/protocol.
calib_scores = rng.normal(size=(500, 3))
target_scores = rng.normal(size=(500, 3))
kga.evidence(calib_scores, target_scores)
certificate = kga.certify_evidence(estimator, protocol_sha256=protocol_sha)
print(kga.decide(certificate))
```

Unavailable evidence is not a certified FREEZE. The maintained service records
ABSTAIN and retains the frozen predictor when no usable benefit interval exists;
the low-level package raises explicit validation errors and invalidates cached
authority. Malformed HTTP requests are rejected before a decision is assessed.
The score-only HTTP `proxy` mode is diagnostic and produces no benefit certificate;
`full` mode is a paired-benefit or external-estimate audit, not a label-free
deployment estimator.

The installed package and CLI are `kga` (see the explicit package include list in
`pyproject.toml`). The older `docs/research/kbound/kbound_pkg/kbound` prototype is
retained for historical reproduction, not for certified deployment. In particular,
its heuristic gate and gradient-scaling optimizer do not implement the maintained
ABSTAIN/retain-frozen contract. Do not treat their legacy action strings as
certified decisions or use them as the deployment quickstart.

The experiment runners in `experiments/kbound/` are separate from the package. The target execution of the
So2Sat study is disabled, and there is no target result for it.

## Results

The numbers of the revised paper are in the PDFs in [`paper/`](paper/). [`paper/TABLE_MAP.md`](paper/TABLE_MAP.md)
names the result files and scripts behind each table, and the folder table above lists the records. In short:

- **Calibration on the scored corruption types.** The gate made 0, 0 and 1 false adaptations per 2,160
  CIFAR-10-C cells for Tent, EATA and SAR, and 2 to 14 per 4,800 CIFAR-100-C cells on two models.
  Always-adapt adapted without benefit in 10 to 44% of cells.
- **Interval coverage.** The 90% intervals contained 87 to 91% of the benefits for held-out stream settings,
  and 37 to 75% on unseen corruption types.
- **Radius from held-out types.** It restored 85 to 92%, with at most two false adaptations, at higher regret.

## Repository layout

```text
paper/                     Revised manuscript, supplement, table map, table check and replication guide
kga/                       Python package of the decision rule
experiments/kbound/        Experiment code, records and results
docs/research/kbound/      Lean 4 proofs (formal/), sources of earlier versions, scripts
docs/research/multiclass_vector_capacity/   Separate theory study
research_lock/             Protocols fixed before the runs (internal, not publicly pre-registered)
deploy/                    Reference HTTP service
AETTA/, external/          Code of published methods (vendored copy; Git submodules)
scripts/, src/, tests/     Helper scripts and test suite
audits/                    Integrity log of June 2026
```

`pip install -e .` is enough for the package. The `requirements*.txt` files pin the environments of the
experiments and of the continuous integration. A full clone takes several hundred megabytes, because records
and three model checkpoints are part of the repository.

## Formal verification (Lean 4)

To build the Lean proofs:

```bash
cd docs/research/kbound/formal
bash build.sh
```

The build and the axiom audit cover the 238 registered declarations. They include exchangeable residual coverage,
the filtered Ville inequality, finite-product testing bounds, bounded concentration and a measurable
correctness-field frontier. The unrestricted form of an older one-bit extension is refuted by a counterexample
and is not claimed. No formal result certifies empirical preprocessing or the transfer of a calibration. Scope and
limits are described in [`docs/research/kbound/formal/README.md`](docs/research/kbound/formal/README.md).

## Citation

If you use K-Bound or KGA in your research, please cite our manuscript:

```bibtex
@unpublished{alkhushayni2026kbound,
  title     = {K-Bound: An Exact Frontier for When Label-Free Test-Time Adaptation Is Knowable},
  author    = {Alkhushayni, Suboh and Niroula, Pratik and Al-zaleq, Du'a and Al-yousef, Ali},
  note      = {Manuscript submitted to AI (MDPI); under revision},
  year      = {2026},
  url       = {https://github.com/Pratikn03/K-Bound}
}
```

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
