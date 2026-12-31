# Deviations from PROTOCOL_v1.md

Every entry gives the date, what changed, why, whether any confirmatory outcome had been seen, and the cells affected.

| Date | Deviation | Reason | Outcomes seen? | Cells affected |
|---|---|---|---|---|
| 27 December 2026 | The analysis script contains a rounding check that the protocol does not name: a second fit of the three KGA gates on the stored single-precision values, reported for disclosure. No verdict, gap or interval depends on it. It is declared under CHOICES in LOCK part 2. | An independent review of the script asked that it be declared; the protocol could no longer be edited because LOCK part 1 had been written. | No. No confirmatory record had been read; the run was in progress and only its progress lines had been seen. | None |
| 27 December 2026 | The deadline of section 9.5 is written in LOCK part 1 as "2026-12-28T12:00 local time", without a time-zone offset. The analysis script reads it with the offset of the lock's own time stamp (-06:00). | Wording of the lock file. | No. | None |
| 27 December 2026, 16:25 (-06:00), entered while the run stood at 122 of 288 conditions | Three validity checks are added between the end of the run and the analysis. Two of them open the confirmatory records before the analysis script does. Details, rules and checksums are in the section "Validity checks added on 27 December" below. The analysis, its script and both parts of the lock are unchanged. | An audit of older records of the paper, finished on this day, found cells of an older ImageNet-C panel whose frozen-model features were wrong. They came from single forward passes of 1,024 images on the Apple GPU; the cause is not known. This study evaluates its 400-image pool in single forward passes on the same GPU. | No. No confirmatory record had been opened by any program other than the generator. The checks print and store differences only. | None is changed. Check 1 reads all 288 conditions; check 3 computes 39 cells again into a separate file that the analysis does not read. |

## Validity checks added on 27 December

Fixed at 16:25 (-06:00) on 27 December 2026, before the run ended and before any confirmatory record was opened.

**Check 1, frozen model, all 288 conditions** (`validity/frozen_check.py`). For every condition the pool is rebuilt from the saved
image names and the frozen model is run on the CPU in chunks of 50 images. Four saved values that depend only on the frozen model
and the pool are compared with the result: the frozen accuracy and the three pre-adaptation features. The script keeps only these
fields of a record and prints differences only. A condition agrees if the frozen accuracy is off by at most one image of 400 and
each feature by at most 1e-3.

**Check 2, GPU against CPU, nine development conditions** (`validity/device_check.py`). No confirmatory record or type is used.
For one condition of each development type and composition (five mild, four aggressive at the locked learning rate) the script
computes the cells as the generator does and then runs the same models on the same pool on the CPU: the frozen model, the model
with re-estimated statistics only, and the three adapted models (45 passes). A pass agrees if no image has logits that differ by
more than 1% of the largest absolute logit of that pass (at least 1). The number of images whose predicted class differs and the
difference in accuracy are reported as well.

**Check 3, re-run of 13 confirmatory conditions** (39 cells). The locked generator is run again, unchanged and with the same lock,
on every 23rd condition of the plan starting with the sixth (`--shard 5/23`): one or two conditions of each of the 12 types, each
of the 12 kinds of condition at least once, 7 of replicate 0 and 6 of replicate 1. It writes to `records/validity_rerun.jsonl`.
`validity/compare_rerun.py` then compares these cells with the saved ones. It prints how many cells differ and by how much, never a value.

**Rules.**
1. If a condition does not agree in check 1, or a pass does not agree in check 2, or check 3 finds a difference in a value that does
   not depend on the adaptation (image lists; frozen accuracy or accuracy with statistics only off by more than one image; a
   pre-adaptation feature off by more than 1e-3), the confirmatory records are **not analysed**. The evaluation step of the generator
   is then replaced by one that is checked against the CPU, the lock is amended, and all 288 conditions are computed again with the
   same plan and seeds. The records set aside are kept and the paper reports this.
2. Differences in check 3 in values that depend on the adaptation are reported in the paper: the number of cells identical in every
   number, the largest difference in the benefit, and the number of cells off by more than half a percentage point. If more than 4 of
   the 39 cells are off by more than half a point, the analysis waits until the cause is found and entered in this file.
3. The three checks are reported whatever they show.

**What was known when this was fixed.** Check 1 had been run on the 18 development conditions of the pilot: all agree, the frozen
accuracy exactly and the features to within 6e-7 (`validity/results/frozen_check_development.json`). `compare_rerun.py` had been tried
on the nine cells of the smoke test against the same cells of the pilot: identical in every number. Check 2 had not been run, because
the GPU was in use by the run. No outcome of a confirmatory cell was known.

**Checksums (SHA-256) of the scripts at this time.**
- `validity/frozen_check.py` 762dad07c3d3b848a282284c96d1d5fef5495eda812a0291bb7ce233e988dd2b
- `validity/device_check.py` aab675e21d643001aeee0cdc36ba31db659fb60355877e62f30addad1f7db087
- `validity/compare_rerun.py` 9a6c8e0942719a762f80f32108b761e7745a4a842bbfaafbf04e2bc38766fc71

`device_check.py` could not be tried before this entry. If it has to be corrected to run, the correction and the new checksum are
entered here before check 2 is used.

**Note of 27 December 2026, 21:30 (-06:00), on how check 1 was run.** `frozen_check.py` was not changed (same checksum). To save time, its work was divided:
the first 65 conditions of the record file were checked by one process (log `validity/results/frozen_check_confirmatory_part0.log`; that process was stopped
before it wrote its report), and the other 223 conditions by three processes side by side, each given a file holding the unchanged record lines of its
conditions (reports `frozen_check_confirmatory_part1.json` to `part3.json`). Check 2 ran once, with the script as registered. Check 3 ran once with the locked
generator. No outcome of a confirmatory cell had been seen when this note was written.

**Results of the three validity checks, entered on 27 December 2026 at 22:25 (-06:00), before the analysis was started.**
- Check 1: all 288 conditions agree (65 + 223). Frozen accuracy identical in every condition; largest difference in a pre-adaptation feature 9.5e-7.
- Check 2: 45 passes on nine development conditions; no image over the tolerance; largest relative logit difference 2.3e-6; no image with another predicted class. The script ran as registered, without correction.
- Check 3: 39 cells computed again; all 39 identical to the saved cells in every number.
By rule 1 the confirmatory records are analysed. No outcome of a confirmatory cell had been seen when this was written.
