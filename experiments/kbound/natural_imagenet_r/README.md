# ImageNet-R: unseen rendition types

KGA and simpler rules on ImageNet-R with whole rendition types held out. Main Table 11 and supplement
Tables S64 to S70 report the results.

| Path | Content |
|---|---|
| `protocol/PROTOCOL_v1.md` | Protocol, fixed before the confirmatory run according to the authors' records; internal, not publicly pre-registered |
| `protocol/DEVIATIONS.md` | Deviations and validity checks |
| `protocol/LOCK.json`, `LOCK_PART2.json` | Hashes of the protocol, the code and the inputs |
| `gen_cells.py`, `prepare_images.py`, `pilot_choice.py` | Generator of the cells, image preparation and choice of the variant |
| `records/` | Records: `confirmatory.jsonl` is the main run (288 conditions, 864 cells); the other files belong to the pilot and the checks |
| `analyze.py`, `results/` | Analysis script and its results |
| `validity/`, `tests/` | Validity checks and tests |

## Running the analysis again

The script needs Python 3.12.13 with the versions in `paper/requirements-imagenet-r-py312.txt` and refuses others. It
does not write over an existing analysis, so move the saved results first. From the repository root:

```bash
S=experiments/kbound/natural_imagenet_r
mv $S/results $S/results_published
python -I $S/analyze.py --records $S/records/confirmatory.jsonl
diff $S/results/analysis.md $S/results_published/analysis.md
```

It takes one to two minutes. `analysis.json` differs from the saved file only in the time stamp. The help text of the script names the
records file `confirmatory_v1.jsonl`; the file in this folder is `confirmatory.jsonl`. The tests run as a script:

```bash
python -I $S/tests/test_analysis.py
```

## What needs a GPU and the data set

The cells need ImageNet-R (see `DATA.md`), the ResNet-50 weights `resnet50-19c8e357.pth` of torchvision and a GPU with
about 8 GB of memory. If CIFAR-10-C images are missing, the imported generator `cifar_tent_mps_v2.py` names a file
`README_DECISIVE.md` that is not in the repository; `DATA.md` replaces it.

## Notes on the wording

The protocol is fixed by its hash and is kept as written. It contains working language and names points that were open at
that time. `protocol/PROTOCOL_DRAFT.md` is an earlier draft, `SCEPTIC_VALIDITY.md` a review of the validity of the
design, and `ANALYSIS_REVIEW.md` and `GENERATOR_REVIEW.md` record internal checks of the code.
