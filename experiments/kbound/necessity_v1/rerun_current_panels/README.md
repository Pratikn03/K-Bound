# Necessity search rerun on the current panels (27 December 2026)

`necessity_nn.py` here is the script from the parent folder with two changes: the input
paths point at `results/reconciled_panels_v1/source` (the panels the current manuscript
uses) and are resolved relative to this file, and the benchmark check reads the record
field because the reconciled files have no top-level `benchmark` key.

Run from anywhere with numpy and scipy: `python necessity_nn.py` (about two minutes).

## What changed against the original run (older panels)

- ImageNet-C: unchanged. Three law-level pairs with statistically indistinguishable
  label-free evidence and resolvably opposite benefit sign. The strongest is Tent,
  `gaussian_noise|s1|small|aggressive|imbalanced` against
  `impulse_noise|s3|small|aggressive|iid`: Hotelling d2 = 2.34, mean benefit -0.0533
  (95% CI -0.0811 to -0.0255) against +0.0350 (+0.0234 to +0.0466).
- CIFAR-10-C: the panel differs in its SAR records only (Tent and EATA records are identical). All five SAR
  stream seeds were rerun under one pinned software stack after the archived seed 0 could not be reproduced;
  seed 0 changed materially (53% non-beneficial cells before, 12% after) and seeds 1-4 are essentially unchanged. Law-level opposite pairs: 0 in
  both runs. Cell-level matched pairs at q = 0.95 with opposite sign: 1,572 of 252,552
  (0.62%) against a permutation null of 14.9%; the original run had 1,194 of 252,277
  (0.47%) against 18.5%.
- Matched pairs disagree in sign far less often than chance on both benchmarks
  (about 24 times less on CIFAR-10-C, 1.5 times less on ImageNet-C), so the evidence is
  informative on these grids. The result is an existence statement, not a frequency one.

The original run on the older panels was also reproduced exactly on this machine before
this rerun (same counts at every level).
