# Evidence of the release of 23 September 2026

This page describes the evidence files of that release and how to check them. The files under `output/next_phase/` are not
in Git. They are in the evidence archive of the release. [`evidence_manifest.json`](evidence_manifest.json) lists them with
their SHA-256 values.

## Records of each study

| Study | Active authority and required interpretation |
| --- | --- |
| Calibration | `calibration_value_v1/FINAL_RESULTS_SUMMARY.json`, plus `group_risk_report_05/GROUP_RISK_CORRECTION_RECEIPT.json` and its group metrics. Original `report_03` CIFAR/mixed results and `attempt_04_imagenet_schema_corrected` ImageNet results remain separate. All are retrospective. |
| Paired transport | `paired_transport_v1/receipt.json`, `summary.json`, counts, decisions, outcomes, witnesses, execution sources, and seal. Assumption-violating negative controls remain visible. |
| Natural shift | `natural_v2/calibration_summary.json` and `gate_screen_v2.json`. If eligibility fails, preserve `STOP_NO_TARGET_ACCESS`; no target scoring authority exists or is required. If eligibility passes and authorized target execution completes, additionally bind `target_inference_v2.json`, target decisions/prediction inventories, and reveal receipts. |
| Deployment lifecycle | `deployment_v4/summary.json`, protocol, journal and executed-source snapshots; retain `deployment_v1`, `deployment_v2`, and `deployment_v3` as superseded, not final timings. |
| Natural execution costs | `natural_cost_v1` records the real neural pipeline on the already opened development city, across all five checkpoints with three repeats. Its final receipt must identify timings, memory, exact inputs and executed source; these are cost observations, not held-out effectiveness results. |
| Docker service | The final-source `docker_v2/summary.json`, protocol and log; retain `docker_v1` as preliminary. The certificate service does not demonstrate neural adaptation execution or field deployment. |

## Names used in the supplement of that version

The supplement names files by short identifiers. Their locations are:

| Displayed identifier | Repository or evidence-archive location |
| --- | --- |
| `reconciled_panels_v1/source_manifest.json` | `experiments/kbound/results/reconciled_panels_v1/source_manifest.json` |
| `PAIRED_ARRAY_PROVENANCE_AUDIT.json` | `experiments/kbound/results/cifar_paired_array_audit_20260912.Q4GKLg/PAIRED_ARRAY_PROVENANCE_AUDIT.json` |
| `cct20_release_manifest.json` | `docs/research/kbound/paper/generated/cct20_release_manifest.json`; inference identity: `upstream_artifacts.two_way_inference` |
| `task4_matched_sar_v1/TASK4_MATCHED_SAR_MANIFEST.json` | `experiments/kbound/results/task4_matched_sar_v1/TASK4_MATCHED_SAR_MANIFEST.json` |
| `calibration_value_v1/FINAL_RESULTS_SUMMARY.json` | `output/next_phase/calibration_value_v1/FINAL_RESULTS_SUMMARY.json` |
| `paired_transport_v1/receipt.json` | `output/next_phase/paired_transport_v1/receipt.json` |
| `natural_v2/precalibration_seal_v2.json` | `output/next_phase/natural_v2/precalibration_seal_v2.json` |
| `kbound_decide.py` | `docs/research/kbound/scripts/kbound_decide.py`; maintained LOO implementation, not original historical execution identity |
| `fit_and_calibration_receipts.json` (CIFAR/checkpoints) | `output/next_phase/calibration_value_v1/report_03/fit_and_calibration_receipts.json` |
| `release/cct20_public_evidence_bundle.zip` | `docs/research/kbound/release/cct20_public_evidence_bundle.zip` |
| `tent_citymean5_checkpoint_ridge_v2.json` | `experiments/kbound/so2sat/tent_citymean5_checkpoint_ridge_v2.json` |

## How to check the archive

Run from the root of the repository, with `PYTHONPATH=.` and the path of the downloaded evidence archive:

```bash
python docs/research/kbound/scripts/build_next_phase_evidence.py \
  --manifest docs/research/kbound/next_phase/evidence_manifest.json \
  --archive PATH_TO_EVIDENCE_ARCHIVE.zip --check
python docs/research/kbound/scripts/verify_release_checksums.py \
  docs/research/kbound/KBOUND_RELEASE_SHA256SUMS.txt --root .
```

The second command compares the files at the paths in the list. It reports files that are only in the release as missing.

## Limits

- A passed check concerns bytes and software. It does not show novelty, exchangeability, a valid transport budget or
  value in production.
- The calibration comparison is retrospective. The So2Sat calibration did not meet its fixed criterion, so the target was
  never opened. The harmful negative controls of the transport study are part of the evidence.
- The camera study has not been carried out.
