# Computational cost of the KGA gate (CIFAR-10-C)

Measures the cost of three policies in the same way on one machine: always use the frozen model, always
adapt, and the KGA gate. These are timings, not accuracy.

- `run_timing.py`: the measurement. It imports the generator `docs/research/kbound/scripts/cifar_tent_mps_v2.py`
  by path and does not change it.
- `start_after_officehome.sh`: waits for another GPU job to end, then starts the measurement.
- `results/timing.json`: every single reading, the device, library versions, settings and file hashes.
- `results/timing.md`: the table for the supplement, made from `timing.json`.
- `results/run.log`: the log.

The files `timing.json` and `timing.md` exist only after the GPU run. `timing.json` has `"complete": true`
when all repeats are done.

## What is timed

ResNet-18 with the original checkpoint, batch sizes 200, 16 and 8, mild and aggressive strength, adapters
Tent, EATA and SAR, two conditions (Gaussian noise and fog, severity 5, iid stream), five repeats after a
warm-up.

- a: the frozen model predicts the pool of 2,000 images.
- b: the adapter runs on the stream, then the adapted model predicts the pool.
- c: the 11 label-free features, one regressor prediction and the interval test.
- d: once for each adapter, on the CPU: fit the regressor and the conformal radius on the saved records.

Always freeze costs a. Always adapt costs b. KGA costs b + c for every cell, plus d once. The gate needs the
adapted model to compute its features, so it does not save adaptation time.

Before the timing, the entropy gradient on the device is compared with the CPU. The run stops if they differ
by more than 2%. Stream batches require a gradient, because older PyTorch versions give wrong BatchNorm
gradients on Apple GPUs without it.

## Run

    python -B run_timing.py --device mps

Short test on the CPU, written to another folder:

    python -B run_timing.py --device cpu --repeats 1 --conditions "gaussian_noise|5|iid" \
        --batches tiny --strengths mild --skip-loo --out OTHER_FOLDER

This folder is covered by a `.gitignore` rule; use `git add -f` to add it.
