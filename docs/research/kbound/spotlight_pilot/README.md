# Pilot: does gating with KGA lower the error of the best single TTA method?

This is a small feasibility test before a larger ImageNet-C/ViT run. It tests, on CIFAR-100-C, whether the K-Bound knowability gate used as a
**meta-TTA router** has a lower error than the best single adapter. It is not part of the revised paper.

Read `SPOTLIGHT_PILOT_PROTOCOL.md` first — it was written before the run (internal, not publicly pre-registered),
with the criterion and all three possible outcomes fixed in advance.

## Run it (free GPU — Google Colab or Kaggle)

1. New Colab notebook → Runtime → **GPU (T4)**.
2. Upload `kga_meta_tta_pilot.py`, then in a cell:
   ```
   !pip -q install robustbench
   !python kga_meta_tta_pilot.py --seeds 0 1 2 --n_examples 2000 --probe_k 64
   ```
   (~30–90 min. First run downloads CIFAR-100-C ≈ 3 GB to `./data`.)
3. Output → `kga_meta_pilot_results.json` with the verdict.

Quick smoke test (2 min): `--seeds 0 --n_examples 200`.
Pure label-free gate (no probe labels): `--probe_k 0`.

## How to read the verdict (decided in advance, not after)

| verdict | meaning | next step |
|---|---|---|
| **CONVERTS** | KGA-Meta mean error < best single AND 95% CI of the gap excludes 0 | plan and run the ImageNet-C / ViT-B study |
| **PARTIAL** | beats some adapters, ties the best | report as a selection result, without a claim of lower error |
| **FAILS** | no improvement over best single | null result; report as it is |

The protocol forbids retuning after the verdict.

## Scope

- **Pool = {frozen, Tent, EATA-lite}** for speed. For a full comparison, plug in the
  **official** adapters:
  - Tent — https://github.com/DequanWang/tent
  - EATA — https://github.com/mr-eggplant/EATA
  - SAR — https://github.com/mr-eggplant/SAR
  - CoTTA — https://github.com/qinenergy/cotta
  - RoTTA — https://github.com/BIT-DA/RoTTA
- **Model/data** via RobustBench (`Hendrycks2020AugMix_WRN`) so numbers are literature-comparable.
- The gate runs at the **target-label-light** operating point (k labels/corruption) that K-Bound
  already legitimizes; `--probe_k 0` tests the stricter pure-label-free gate.
- A CIFAR-100-C CONVERTS is **necessary, not sufficient** — a general claim needs the
  ImageNet-C / ViT-B replication at scale.
