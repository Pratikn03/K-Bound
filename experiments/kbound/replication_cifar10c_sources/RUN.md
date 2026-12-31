# Running the CIFAR-10-C replication on independently trained source models

**Superseded, 27 December 2026.** The run was moved to Google Colab: see `protocol/PROTOCOL_v2.md` and `colab/README_COLAB.md`.
The plan below was for the author's Mac under protocol version 1 and was never started. The notes for writing `analyze_replication.py` at the end still apply
(record names and layout: protocol version 2, 1.3 and 2.7).

Protocol: `protocol/PROTOCOL_v1.md` (it decides if this file differs). All commands start from the repository root.

**Status, 27 December 2026: not started.** `run_replication.py` and `analyze_replication.py` do not exist yet, so the commands below cannot run
until both are written to the protocol and reviewed (notes at the end). Nothing has to be trained or downloaded.

## Before starting

- Decide about a further checkpoint and confirm the limits in section 5 of the protocol. Both are closed once the protocol is frozen.
- Mains power, lid open, and no other GPU job. Another study was using the GPU on the day of the review and roughly doubled the times.
- Do not open files under `records/` for M101 or M102 before the end; they contain outcomes in plain text.

## Commands

    export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
    GRID_PYTHON="$HOME/.venv_wilds/bin/python"     # Python 3.12.13, torch 2.5.1, torchvision 0.20.1, numpy 2.4.6
    ANALYSIS_PYTHON=python3.11                      # Python 3.11.14, numpy 2.3.5, scipy 1.17.1, scikit-learn 1.9.0
    STUDY=experiments/kbound/replication_cifar10c_sources
    DATA=experiments/kbound/cifar
    NEW=experiments/kbound/results/task1_independent_models_replication
    SAVED=experiments/kbound/results/reconciled_panels_v1/source/cifar10c
    PROTO=$STUDY/protocol/PROTOCOL_v1.md
    M0=$DATA/resnet18_cifar.pt; M101=$NEW/resnet18_seed101.pt; M102=$NEW/resnet18_seed102.pt

    # 1. Analysis code against the saved records, and the shuffled test run (gate G4)
    "$ANALYSIS_PYTHON" $STUDY/analyze_replication.py check --saved $SAVED --out $STUDY/gates

    # 2. Freeze protocol and code; then gates G1-G3
    "$GRID_PYTHON" $STUDY/run_replication.py freeze --protocol $PROTO --out $STUDY/protocol/FREEZE.json
    caffeinate -i "$GRID_PYTHON" $STUDY/run_replication.py gate --data-root $DATA --saved $SAVED --ckpt M0=$M0 --ckpt M101=$M101 --ckpt M102=$M102 --out $STUDY/gates

    # 3. Regenerate the defective part of the original panel
    caffeinate -i "$GRID_PYTHON" $STUDY/run_replication.py grid --data-root $DATA --ckpt M0=$M0 --seed 0 --methods tent eata --protocol $PROTO --out $STUDY/records

    # 4. Replication grid, 10 blocks; after an interruption run the same loop again
    for S in 0 1 2 3 4; do
      for C in M101=$M101 M102=$M102; do
        caffeinate -i "$GRID_PYTHON" $STUDY/run_replication.py grid --data-root $DATA --ckpt $C --seed $S --methods tent eata sar --protocol $PROTO --out $STUDY/records || break 2
      done
    done

    # 5. ONLY if gate G2 reported "fallback": the rest of the original checkpoint (finished cells are skipped)
    # for S in 0 1 2 3 4; do caffeinate -i "$GRID_PYTHON" $STUDY/run_replication.py grid --data-root $DATA --ckpt M0=$M0 --seed $S --methods tent eata sar --protocol $PROTO --out $STUDY/records || break; done

    # 6. Repeats, export, analysis
    caffeinate -i "$GRID_PYTHON" $STUDY/run_replication.py repeat --data-root $DATA --ckpt M101=$M101 --ckpt M102=$M102 --out $STUDY/repeats
    "$GRID_PYTHON" $STUDY/run_replication.py export --records $STUDY/records
    "$ANALYSIS_PYTHON" $STUDY/analyze_replication.py run --records $STUDY/records --saved $SAVED --repeats $STUDY/repeats --out $STUDY/results

To stop for good before step 4 is complete, first record it, before opening any outcome (protocol 2.11):

    "$GRID_PYTHON" $STUDY/run_replication.py stop --reason "<time or hardware reason>" --amendments $STUDY/protocol/AMENDMENTS.md

## Time

| Step | GPU free | GPU shared as on the day of the review |
|---|---|---|
| 2. Gates | 0.7 h | 1 h |
| 3. Original checkpoint, seed 0, Tent and EATA (864 cells) | 3.1 h | 5.7 h |
| 4. Replication grid (12,960 cells; 10 blocks of 5.7 or 9.9 h) | 57 h | 99 h |
| 6. Repeats and analysis | 0.8 h | 1 h |
| **Total** | **about 62 h** | **about 106 h** |
| 5. Only in the fallback case (5,616 cells) | + 25 h | + 44 h |

The first column comes from the scout's timings, which match the recorded original runs; no timing was taken on a free GPU. The second column was measured with the
gradient repair. Writing and reviewing the two scripts is not included.

## Notes for writing the scripts

- Import the generator, do not copy or edit it. Do not use its `get_cifar_model` (trains if the file is missing) or `run_cifar_benchmark`.
- `freeze` also hashes `analyze_replication.py` and the repository scripts it imports.
- Give each adapter call new stream copies: `[b.detach().clone().requires_grad_(True) for b in stream]`.
- `revision_r1/e1_coverage_factorial.py` and `revision_r5_paper_support/s7_unseen_type_designs.py` have no side effects on import but read the saved
  panel from fixed paths, and their `main()` overwrites published result files. Import their functions, supply the data yourself, never call `main()`.
- Importing is also how the folds stay the same for each checkpoint: they depend on adapter, stream seed and condition, not on the checkpoint.
- Every transfer fit must assert that its development rows contain neither the target checkpoint nor the scored stream seed.
- The analysis must refuse to open incomplete records without a stop entry.
- The list of adapters must not count as a changed setting on resuming: step 5 adds SAR to a block that step 3 ran with Tent and EATA.
