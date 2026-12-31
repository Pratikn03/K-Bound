# Computational cost of the three policies on CIFAR-10-C

Hardware: Apple M5, 16 GiB memory, 10 CPU cores. Networks ran on the GPU, through PyTorch MPS. The regressor ran on the CPU.
Software: Python 3.12.13, PyTorch 2.5.1, scikit-learn 1.9.0. Date: 2026-12-28.

One cell is one adaptation stream and one pool of 2000 images to predict. Times are seconds per cell: median (smallest to largest). Each entry has 5 repeats on each of 2 conditions (gaussian_noise severity 5 iid, fog severity 5 iid). The last three columns are medians in milliseconds per predicted image.

| Batch size | Strength | Adapter | Always freeze (a) | Always adapt (b) | Gate extra (c) | KGA (b + c) | KGA / adapt | Freeze, ms per image | Adapt, ms per image | KGA, ms per image |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 200 | mild | Tent | 0.63 (0.63 to 0.63) | 7.53 (7.52 to 7.54) | 1.35 (1.35 to 1.36) | 8.88 (8.87 to 8.90) | 1.18 | 0.32 | 3.77 | 4.44 |
| 200 | mild | EATA | 0.63 (0.63 to 0.63) | 7.97 (7.97 to 7.98) | 1.35 (1.35 to 1.36) | 9.32 (9.32 to 9.34) | 1.17 | 0.32 | 3.99 | 4.66 |
| 200 | mild | SAR | 0.63 (0.63 to 0.63) | 14.5 (14.5 to 14.5) | 1.35 (1.35 to 1.36) | 15.9 (15.9 to 15.9) | 1.09 | 0.32 | 7.26 | 7.93 |
| 200 | aggressive | Tent | 0.63 (0.63 to 0.63) | 34.8 (34.8 to 34.8) | 1.35 (1.35 to 1.36) | 36.1 (36.1 to 36.2) | 1.04 | 0.31 | 17.4 | 18.1 |
| 200 | aggressive | EATA | 0.63 (0.63 to 0.63) | 36.3 (36.3 to 36.4) | 1.35 (1.35 to 1.36) | 37.7 (37.7 to 37.8) | 1.04 | 0.31 | 18.2 | 18.8 |
| 200 | aggressive | SAR | 0.63 (0.63 to 0.63) | 69.7 (69.7 to 69.7) | 1.35 (1.35 to 1.36) | 71.0 (71.0 to 71.1) | 1.02 | 0.31 | 34.8 | 35.5 |
| 16 | mild | Tent | 0.63 (0.63 to 0.63) | 1.29 (1.29 to 1.29) | 1.35 (1.35 to 1.35) | 2.64 (2.63 to 2.64) | 2.05 | 0.31 | 0.64 | 1.32 |
| 16 | mild | EATA | 0.63 (0.63 to 0.63) | 1.58 (1.58 to 1.60) | 1.35 (1.35 to 1.36) | 2.93 (2.92 to 2.96) | 1.85 | 0.31 | 0.79 | 1.47 |
| 16 | mild | SAR | 0.63 (0.63 to 0.63) | 2.05 (2.05 to 2.07) | 1.35 (1.35 to 1.35) | 3.40 (3.39 to 3.42) | 1.66 | 0.31 | 1.03 | 1.70 |
| 16 | aggressive | Tent | 0.63 (0.63 to 0.63) | 3.57 (3.57 to 3.58) | 1.35 (1.35 to 1.36) | 4.93 (4.92 to 4.93) | 1.38 | 0.31 | 1.79 | 2.46 |
| 16 | aggressive | EATA | 0.63 (0.63 to 0.63) | 4.97 (4.96 to 4.99) | 1.35 (1.35 to 1.36) | 6.33 (6.32 to 6.34) | 1.27 | 0.31 | 2.49 | 3.16 |
| 16 | aggressive | SAR | 0.63 (0.63 to 0.63) | 7.32 (7.31 to 7.34) | 1.35 (1.35 to 1.36) | 8.67 (8.66 to 8.69) | 1.18 | 0.31 | 3.66 | 4.33 |
| 8 | mild | Tent | 0.63 (0.63 to 0.63) | 1.06 (1.06 to 1.10) | 1.35 (1.35 to 1.36) | 2.41 (2.41 to 2.45) | 2.27 | 0.32 | 0.53 | 1.21 |
| 8 | mild | EATA | 0.63 (0.63 to 0.63) | 1.41 (1.40 to 1.42) | 1.35 (1.35 to 1.36) | 2.76 (2.75 to 2.77) | 1.96 | 0.32 | 0.70 | 1.38 |
| 8 | mild | SAR | 0.63 (0.63 to 0.63) | 1.56 (1.55 to 1.57) | 1.35 (1.35 to 1.35) | 2.91 (2.90 to 2.92) | 1.86 | 0.32 | 0.78 | 1.46 |
| 8 | aggressive | Tent | 0.63 (0.63 to 0.63) | 2.45 (2.43 to 2.49) | 1.35 (1.35 to 1.36) | 3.80 (3.78 to 3.84) | 1.55 | 0.31 | 1.23 | 1.90 |
| 8 | aggressive | EATA | 0.63 (0.63 to 0.63) | 4.16 (4.15 to 4.18) | 1.35 (1.35 to 1.36) | 5.51 (5.50 to 5.54) | 1.32 | 0.31 | 2.08 | 2.76 |
| 8 | aggressive | SAR | 0.63 (0.63 to 0.63) | 4.92 (4.91 to 4.94) | 1.35 (1.35 to 1.37) | 6.27 (6.26 to 6.29) | 1.27 | 0.31 | 2.46 | 3.13 |

## One-time cost (d), once for each adapter

- Fit the regressor and the radius on 432 saved records (one stream seed, 70% for the fit, 30% for the radius): 0.0559 (0.0546 to 0.0579) s, on the CPU.
- The five-fold evaluation used for the paper's panel, on the same 432 records: 0.24 (0.24 to 0.25) s. It is an evaluation step, not a deployment step.
- The older leave-one-out evaluation in the generator (432 fits): 32.1 s, one reading, Tent.
- Making the 432 labelled records takes longer than the fit. Each record needs a, b and the features. An estimate from the medians above, with the same number of records in each of the six settings, is 75.1 min for Tent, 82.0 min for EATA, 134 min for SAR. This is a calculation, not a measurement. The cost of the labels is not included.

## How to read the table

- Always freeze costs a for every cell. Always adapt costs b. KGA costs b + c for every cell, plus d once.
- The gate needs the adapted model. Five of the 11 features describe the adapted model or its update, and three more compare it with the frozen model. So KGA adapts first and decides afterwards. It saves no adaptation time when it decides to freeze or to abstain.
- The gate's extra cost c is one pass of the frozen model and one pass of the adapted model over the pool, then one regressor prediction and the interval test. The last two take 0.23 (0.22 to 0.39) ms.
- KGA costs 1.02 to 2.27 times always adapt in these settings (median ratio of each row).
- If the answer is freeze or abstain, the frozen predictions are needed. The frozen pass inside c already computes them, but the present code keeps only the features. Without that reuse, add a for those cells.
- The stream has 800 for batch size 200, 64 for batch size 16, 32 for batch size 8. The per-image columns divide by the 2000 predicted images, not by the stream images. A larger pool for one adaptation gives a smaller cost per image.

## Limits

- One machine, one architecture (ResNet-18), one checkpoint, 32 x 32 images. These are timings, not accuracy.
- Reading files and moving the images to the device are not timed. Their cost is the same for all three policies.
- One warm-up pass was made and thrown away. The device was synchronized before every reading of the clock.
- EATA and SAR skip some samples, so their time depends on the images.
- The code was not optimized for speed.
- Average system load (1 minute) was 1.3 at the start and 1.3 at the end, on 10 CPU cores. Other programs on the machine can lengthen the times.
