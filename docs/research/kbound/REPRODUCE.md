# Reproducing K-Bound

## Current execution boundary — 2026-09-20

The instructions and numerical descriptions below document earlier diagnostic
workflows. They do not supersede [the internal study notes](archive/internal_dev_notes/ACTIVE_NATURAL_STUDY_PLAN.md)
or authorize a rerun of completed experiments. The maintained release route is
`bash docs/research/kbound/runbooks/release_candidate.sh all`; it remains gated
on source/runtime identity and does not train backbones. No full release PASS is
asserted here. Archived notebooks/packets must be read as historical provenance.

Current release packaging uses the separately approved
`release_python_environment_macos_arm64_v2.json` identity under the unchanged
release dependency lock. The preceding profile is preserved, not overwritten or
retroactively authenticated. The migration receipt is
`audits/release_runtime_migration_2026_09_20.json`; a passing environment check is
not a complete publication release pass.

## Required isolated method checks

The strict repository runner also requires `ALINE_PYTHON`, an explicit Python
3.12.12 interpreter with NumPy 2.0.2, SciPy 1.13.1, statsmodels 0.14.6 and pytest.
The ALine test group runs in that interpreter with `ALINE_NATIVE_STAGE=1`; it is
not silently omitted from default discovery. NumPy 2.4.4 was an incompatible
historical pin for SciPy 1.13.1 (which requires NumPy below 2.3). The corrected pin
is for current synthetic verification, not retroactive authentication of any
historical benchmark environment or results. The tests compare against the
hash-authenticated native notebook functions and never launch a benchmark.

Set `KBOUND_ADACONTRAST_REFERENCE` to the existing authenticated AdaContrast
source checkout for the synthetic adapter-equivalence tests. The loader verifies
its declared source hashes. This stage does not load a released checkpoint or
open experimental target images/outcomes. Supply both variables alongside the
selected `KBOUND_PYTHON` when invoking the maintained release runbook.

The POEM synthetic conformance stage requires `POEM_PYTHON` and `POEM_SOURCE`.
Pytest stays in the approved release runtime; the test launches the explicitly
selected native interpreter and authenticates the pinned upstream source bytes.
It uses synthetic inputs and no pretrained checkpoint or benchmark images.
Set `KBOUND_CCT20_ROOT` to the existing sealed CCT-20 evidence bundle for the
original bundle integration checks. The author deferred the unfinished physical-device
camera study to post-publication future work on 2026-09-21. Its artifact-dependent
`edge/tests/test_real_reporting.py` and `tests/test_calibration_split_integrity.py`
are explicitly classified as `future_work_physical_camera_outside_paper_release`.
Their protocol, absent-evidence status and tests are preserved. This paper release
claims no completed physical-device deployment; it neither verifies nor waives the
future study's calibration/held-out evidence. Pure software/protocol tests and the
reported CCT-20 camera-location benchmark remain in the executable release scope.
Before claiming the future study, restore these exact modules to the required gate
and authenticate all original recording, calibration, split and held-out artifacts.

## Historical reproduction notes

This document reproduces the K-Bound short-paper results from committed artifacts. Every headline
number is either (a) rebuilt from raw per-condition logs by the verifier, or (b) traced to a locked
JSON. No external drive is needed.

## 0. Environment
```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock.txt          # numpy, scikit-learn, matplotlib (pinned)
# GPU re-runs additionally need torch + the WILDS/torchvision data (see §3).
```
A `Dockerfile` at the repo root pins the full environment for GPU re-runs.

### 0a. Disclosure: the committed multi-seed runs were NOT produced under one environment

Read this before treating any across-seed spread in this project as seed variance. It is not:
some of it is toolchain variance. Scanned from the 43 committed `result_manifest.json` files
(fix-queue item 19; F4-6, F4-14; `NUMBERS_PACK.md §7.3`).

**CIFAR-10-C stress grid — three distinct stacks across five seeds:**

| seed | git hash | Python | torch | numpy | finished |
|---|---|---|---|---|---|
| **0** | `4896181799ad` | **3.12.13** | **2.5.1** | **2.4.6** | 2026-07-02 |
| 1 | `6a237ed489c3` | 3.14.3 | 2.12.0 | 2.4.4 | 2026-06-11 |
| 2 | `6a237ed489c3` | 3.14.3 | 2.12.0 | 2.4.4 | 2026-06-12 |
| 3 | `6a237ed489c3` | 3.14.3 | 2.12.0 | 2.4.4 | 2026-06-12 |
| **4** | **`571c89f25989`** | 3.14.3 | 2.12.0 | 2.4.4 | 2026-06-12 |

**ImageNet-C — two stacks across seeds 1-4, and seed 0 comes from a third:**

| seed | git hash | Python | torch | numpy | finished |
|---|---|---|---|---|---|
| **0** (via `win_hunt_v5/imagenetc_aggr/`) | `87bf90aaadce` | **3.12.13** | **2.5.1** | **2.4.6** | 2026-07-09 |
| 1, 2 | `27a7e977f033` | 3.9.23 | 2.8.0 | 2.0.2 | 2026-07-15/16 |
| 3, 4 | `1adea4515b8c` | 3.9.23 | 2.8.0 | 2.0.2 | 2026-07-16 |

Four further facts, all verified:

1. **ImageNet-C seed 0's `argv` omits `--severities 1 3 5` and `--max-images 4000`**, both present
   for seeds 1-4. Seed 0 is not the same experiment as seeds 1-4.
2. `pooled_5seed/per_condition_imagenetc_sar_seed0.json` is **md5-identical**
   (`8b655a29360a23ca6fa9f5658f91d95a`) to
   `win_hunt_v5/imagenetc_aggr/per_condition_imagenetc_sar_seed0.json`, so the pooled tree's seed 0
   is a copy of the older run, not a re-run under the seeds-1-4 stack.
3. **`pooled_5seed/` has no `result_manifest.json` at all** — the aggregate that carries the
   ImageNet-C headline records no environment.
4. **0 of 43 run manifests record a scikit-learn version.** `b_hat` comes from
   `GradientBoostingRegressor(subsample=0.8)`, so ε and therefore *every decision* is
   scikit-learn-version-dependent. An independent recompute reproduced the shipped `b_hat` at
   correlation 0.999996-1.000000 but **not bit-for-bit**, which is exactly the signature of an
   unpinned estimator.

**What this permits and forbids.**
*Permitted:* reporting the five seeds as five runs, and reporting their spread as an upper bound on
seed variance. *Forbidden:* calling it a five-seed variance estimate, or attributing any seed-0
outlier to the seed. The CIFAR-10-C SAR quarantine (`archive/internal_dev_notes/CIFAR10C_SAR_QUARANTINE.md`) is the concrete
instance: seed 0's harmful base rate is 0.53 against ~0.10 on seeds 1-4, and seed 0 is also the one
seed on a different Python, torch and commit. Those two facts cannot be separated from the release.

**To close this properly:** re-run seed 0 under the seeds-1-4 stack with the seeds-1-4 `argv`; add
`scikit_learn` to the recorded environment in `result_manifest.json`; add a
`result_manifest.json` to `pooled_5seed/`. Until then every multi-seed claim in the paper must
carry a footnote pointing here.

## 1. Historical one-command verifier (retired; do not execute)

The command below is a historical quotation. Its original bytes are preserved
in the [local-variant archive](archive/preserved_worktree_2026-09-20/README.md).
Use the source-gated release route at the top of this document for current work.
```
python3 docs/research/kbound/scripts/reproduce_headlines.py
```
Exits 0 iff all checks PASS. It:
- **rebuilds** the CIFAR-10-C Tent and EATA beats-both verdicts from the raw per-condition logs
  (`experiments/kbound/results/per_condition_cifar10c_{tent,eata}_seed0.json`) using the exact-rank
  KGA certificate — the verdict is recomputed, not read back;
- checks the decision-gate certificate has FA_u = 0 (`gate_comparison.json`);
- confirms the ImageNet-C SAR, three-source, and Camelyon17 headline numbers are present in the
  locked artifacts (`results_source.json`, `research_lock/KBOUND_MIXED_STREAM_v2.json`,
  `recon_results.json`, `.../imagenetc_aggr/decisive_tta_results.json`).

> **Known failures of this script as of 2026-07-26 — do not report a green run as a clean bill.**
> - `recon_results.json` **does not exist** in this release. The Camelyon17 check either skips or
>   must be repointed at `research_lock/CAMELYON17_PROTOCOL_G_RECONCILED_v2.yaml:29`, which carries
>   the regret triple but **not** the promoted `FA_u = 0`. See `SUBMISSION_LEDGER.md §8`.
> - `.../imagenetc_aggr/decisive_tta_results.json`'s sibling `checkpoint.json` is a NUL-filled
>   iCloud placeholder (`PLACEHOLDER_INVENTORY.md`, group D).
> - The ImageNet-C SAR number this script confirms is the **in-pool** value 0.0264. Under the
>   2026-07-26 leave-one-out-of-pool radius fix it is 0.0289 with FA_u 1/135
>   (`SUBMISSION_LEDGER.md §9`). A check that passes against the old constant is checking the wrong
>   constant.

## 2. Locked artifacts (CI-confirmed headlines)
| Result | Artifact |
|--------|----------|
| CIFAR-10-C Tent/EATA stress beats-both | `results_source.json` (locked_analysis) + raw `per_condition_cifar10c_*` |
| ImageNet-C SAR beats-both | `experiments/kbound/results/win_hunt_v5/imagenetc_aggr/decisive_tta_results.json` |
| Decision-gate comparison | `gate_comparison.json` |
| Three-source mixture (constructed) | `research_lock/KBOUND_MIXED_STREAM_v2.json` |
| Anytime streaming | label-informed offline diagnostic only; not promoted as label-free evidence |
| Exact-rank ablations | `experiments/kbound/results/ablation_exactrank.json` (input SHAs inside) |
| Controller cost profile | `experiments/kbound/results/cost_profile.json` — **NUL-filled placeholder, unreadable** |
| Camelyon17 OOD | **sealed but not recomputable**; `research_lock/CAMELYON17_PROTOCOL_G_RECONCILED_v2.yaml:29` only |

> `cost_profile.json` and `ablation_{alpha,dropout,estimator,transfer}.json` are iCloud
> placeholders with zero readable bytes. The published cost and ablation tables therefore cannot be
> re-derived from this release. Full census and recovery command:
> `PLACEHOLDER_INVENTORY.md`.

## 3. Re-run from logged data (no raw images, seconds each)
```
python3 docs/research/kbound/scripts/ablation_exactrank.py        # alpha/estimator/dropout/transfer
python3 docs/research/kbound/scripts/cost_profile.py              # controller overhead
# The historical anytime script uses target-label window accuracies and is
# intentionally excluded from the label-free reproduction path.
```

## 4. Strengthening harnesses (for camera-ready)
- **Official baselines.** Run the authors' released code on the same conditions —
  POEM <https://github.com/yarinbar/poem> (Bar et al., NeurIPS 2024) and
  AETTA <https://github.com/taeckyung/AETTA> (Lee et al., CVPR 2024; estimator `learner/dnn.py::aetta`) —
  convert their per-condition output to the decisions format, then score:
  ```
  python3 docs/research/kbound/scripts/baseline_decisions_adapter.py --method aetta --input aetta_out.csv --out aetta_decisions.json
  python3 docs/research/kbound/scripts/baseline_decisions_adapter.py --method poem  --input poem_out.json  --out poem_decisions.json
  python3 docs/research/kbound/scripts/official_baselines_headtohead.py \
      --decisions poem=poem_decisions.json aetta=aetta_decisions.json
  ```
  (Without `--decisions` it uses clearly-labelled protocol-matched ports.) Produces the head-to-head
  table with a paired-bootstrap CI on the KGA gap and Holm correction.
- **Multi-seed no-harm.** One command runs seeds 0–4 and aggregates (Camelyon17 fully wired; other
  tracks are templated in the script):
  ```
  bash docs/research/kbound/scripts/run_multiseed.sh camelyon
  ```
  or aggregate existing per-seed runs manually:
  ```
  python3 docs/research/kbound/scripts/multiseed_aggregate.py --track iWildCam \
      --glob "experiments/kbound/results/iwildcam_*seed*/*.json"
  ```
  Emits across-seed mean±std, a seed-level bootstrap CI, a stable-no-harm verdict, and a LaTeX row.
  (`--demo` shows a labelled synthetic example.)

## 5. Full GPU re-run (raw data)
The WILDS/CIFAR/ImageNet runners live in `docs/research/kbound/scripts/` (e.g.
`cifar_tent_mps_v2.py`, `run_wilds_camelyon17.py`, `pacs_vlcs_runner.py`) and regenerate the
per-condition logs consumed above. The protocols fixed before the runs are in `research_lock/*.yaml`. They are internal and were not publicly
pre-registered.
