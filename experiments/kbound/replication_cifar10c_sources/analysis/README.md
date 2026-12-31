# Analysis of the CIFAR-10-C replication

`analyze_replication.py` follows `../protocol/PROTOCOL_v2.md`. Open choices are in `CHOICES.md`. Run everything from the repository root with
Python 3.11.14, numpy 2.3.5, scipy 1.17.1 and scikit-learn 1.9.0 (protocol 4.1). Other versions are refused. No GPU is used. At most two worker processes run.

    A=experiments/kbound/replication_cifar10c_sources/analysis

## Modes

**Gate G4** (saved records of M0 only):

    nice -n 15 python3.11 $A/analyze_replication.py --g4

Part 1 compares with the reference values of 4.2 and 4.4. Part 2 runs the whole program on copies of the saved records in which the outcomes of
M101 and M102 are shuffled. Writes `G4_REPORT.json`. Exit code 1 and the word FAILED if anything does not match. After any change of the code
the gate must be run again: the real mode compares the hashes in the report with the current ones.

**M0 rerun against the saved records** (4.7; allowed before freezing):

    nice -n 15 python3.11 $A/analyze_replication.py --m0-compare --results RESULTS

Opens only `records/original`. Reading a record of M101 or M102 raises an error in this mode. An unfinished rerun is compared cell by cell; the
analysis side by side uses its complete stream seeds. Writes to `results/m0_compare/` or to `--out`.

**Dry run** (invented records only):

    python3.11 $A/analyze_replication.py --make-invented DIR
    nice -n 15 python3.11 $A/analyze_replication.py --dry-run --results DIR --out DIR2 [--assignments 2]

Needs the file `INVENTED.txt` in the results and the mark `"invented": true` in every record. Every output says that it is not evidence.

**Freeze entry** (prints only; the file is changed by the person who freezes):

    python3.11 $A/analyze_replication.py --print-freeze

It holds the hashes of the script, of every repository file it imports, of the 15 files with the saved records of M0, and of `G4_REPORT.json`.
Put the printed key `analysis` into `../protocol/FREEZE_COLAB.json`. `build_bundle.py` rewrites that file and would remove the entry.

**The real analysis, once:**

    nice -n 15 python3.11 $A/analyze_replication.py --results kbound_replication_results.zip

It refuses, in this order: if a real analysis exists in `results/`; if a software version differs; if the freeze entry is missing or a hash of this
script, of an imported repository file, of the saved records or of the protocol differs; if `G4_REPORT.json` does not show a pass of the same code on the same saved
records; if the data are marked as invented; if a block is incomplete and there is no valid stop entry. Only then are the records of M101 and M102 opened.
Then every block is checked for its form (cells, streams, features, accuracies in whole images, NVIDIA GPU, settings, no invented GPU). It also refuses before the
long computation if a heading of `AMENDMENTS.md` or a report of the run would bring a local path into the output. `python -O` is refused.

## Stop entry in `../protocol/AMENDMENTS.md` (2.9, 2.11)

    ## STOP
    date: 2026-12-31
    reason: time - what happened
    blocks complete: original_seed0, seed101_seed0, seed102_seed0
    signed: name
    no outcome of M101 or M102 opened

The reason must begin with `time`, `hardware` or `failed cell`. The list must name exactly the complete blocks. The last entry counts. If all 15
blocks are complete, a stop entry is ignored.

## Output, in `../results/`

- `analysis.json`: every number. `panels` (M0 = rerun, M0s = saved, M101, M102; by adapter: `primary`, `gates`, `unseen`, `fold_sensitivity`),
  `transfer` (T0-T4 with the hashes of the development rows), `transfer_wording`, `verdicts` (with every reading), `across_checkpoints`,
  `M0c_against_M0s`, `environments`, `bad_cells`, `gates`, `stop`, `amendments`, versions and code hashes. Quantities ending in `_pp` are in
  percentage points, those ending in `_images` are sums of images over the cells. A gap is comparator regret minus KGA regret.
- `VERDICTS.md`: the verdicts, the numbers they rest on, and what section 6 of the protocol asks to be reported whatever the result.
  Every verdict of a stopped run is printed with the label "provisional".
- `tables/*.tex`: booktabs fragments. `tab_primary`, `tab_gaps`, `tab_inclusion`, `tab_simple_gates`, `tab_unseen_types`, `tab_fold_sensitivity`,
  `tab_transfer` (order "grid"), `tab_verdicts`, `tab_ranges`, `tab_pairs`, `tab_m0_rerun` (* = saved records made under the defect).

## Tests

    nice -n 15 python3.11 -m pytest -q -p no:cacheprovider -c /dev/null --rootdir $A $A/tests/test_analyze_replication.py

About three minutes. They use constructed panels, invented records in temporary folders, and the saved records of M0. `G4_RUN.log` is the log of the gate run.
