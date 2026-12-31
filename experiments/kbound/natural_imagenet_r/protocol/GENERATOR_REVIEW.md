# Review of the cell generator before the confirmatory run

27 December 2026. Independent reviewer. Reviewed files (SHA-256, first 12 digits): `gen_cells.py` 120836183e1e, `prepare_images.py` d87361c1e676, `kept_images.json` 1e285b45ae35, `dataset_counts.json` f4e2f543d033, `PROTOCOL_v1.md` 7c35d623b85e, imported generator 485b73fe1e79 (the hash named in protocol 1.4).
No network was run and no record or log of this study was opened. Statements marked *read* come from reading code, *run* from executing it.

## Verdict: GO AFTER FIXES

Streams, pools, adapter calls and scoring do what the protocol says. No finding changes the outcome of a cell, so **the pilot does not have to be repeated**. Two fixes are needed before LOCK part 1 (F1, F2); three more are advised (F3 to F5).

## Findings

| No. | Severity | Finding | Changes a cell? |
|---|---|---|---|
| F1 | must fix | The gradient guard accepts NaN | no |
| F2 | must fix | The lock does not cover the class-index file or the protocol | no |
| F3 | should fix | Restart: an unfinished last line; two processes on one file; a changed variant | no |
| F4 | should fix | The pixel cache is not checked against the kept-image list | no (cache checked here, correct) |
| F5 | should fix | The guard covers batch size 16 only | no (a test, not a computation) |
| F6 | note | B carries rounding error of up to 6e-8 | no |
| F7 | note | Input flag: a difference from the paper's grids, and an open question about them | no |
| F8 | note | Docstring, software versions, `kbound_decide.py` | no |

**F1.** `if rel[worst] > tolerance` is false for NaN. *Run:* with {0.001, NaN} the guard passes and reports 0.001, so the NaN is not even visible in the record. With {NaN, 0.5} it also passes, although a second layer is 50% off. Replace the test by
`if not rel or not all(math.isfinite(v) and v <= tolerance for v in rel.values()):`
A finite `gradient_guard` value in the pilot records does not by itself exclude this. Run the corrected guard once on this machine: it uses the same fixed inputs (source weights, first 16 art images), so a pass supports the pilot too. If it fails, stop; the pilot is then not valid.

**F2.** *Run* (stubbed models): the confirmatory plan started with a class-index file whose 200 entries were reversed. That file decides which logits are scored. Add to `hashes`: `class_index=sha256_file(a.classes)`, `protocol=sha256_file(HERE / "protocol/PROTOCOL_v1.md")` and `prepare_images=sha256_file(HERE / "prepare_images.py")`. The present class-index file is correct: its order equals the sorted class folders, and all 200 indices agree with the repository's `imagenet_class_index.json`.

**F3.** *Run* (stubbed models):
- a half-written last line stops the restart with a JSON error. Nothing is damaged, but the file needs a manual repair;
- a complete last line without its newline is worse: the next record is glued to it, and only the following restart fails;
- a lock changed from S1 to S2 with the same output file gives both variants in one file;
- finished cells are read once at the start and the file is not locked, so two processes started on one file would write duplicates (*read*).

Fix, tested: take an exclusive `fcntl.flock` on the output before reading it; cut everything after the last newline; stop if the file holds a duplicate or a cell that is not in the plan or not of the locked variant. Each shard then needs its own output file.

**F4.** `prepare_images.py` skips a type whose cache exists, and the runner checks only the array's shape and the order of the ids. A cache from an older list would be used silently. Assert, when a type is loaded, that ids and labels equal the sorted entries of the kept list, and store the hashes below in the lock.

**F5.** Half of the cells use batch size 8, and the Apple backend compiles a separate graph for each shape. Protocol 3.13 states the limits "first gradient" and "source weights", but not this one. Call the guard for `np.arange(16)` and `np.arange(8)`, record the larger value, and stop if either fails. If size 8 failed, the pilot cells of that size would be invalid. If it is not added, name the limit in 3.13.

**F6.** B is a difference of two 32-bit means. *Run* over all pairs of counts: it differs from (n10 - n01)/400 by at most 5.7e-8, and its sign is always right. The analysis check of protocol 6.13 must allow a tolerance (for example 1e-6), or it will stop on correct cells. The analysis should use (n10 - n01)/400.

**F7.** The paper's own grids pass stream batches that do not require a gradient. This is the only difference in how the adapters are called, and protocol 1.5 states it. It also means that any earlier panel computed on the Apple GPU with an affected torch version may contain the wrong first-layer gradient. This was not examined here. The authors should check it before the paper calls the two studies the same method.

**F8.** The docstring says 27 pilot conditions; there are 18 (81 cells). The lock should hold the software versions of protocol 6.12, at least numpy (random draws) and torch. `kbound_decide.py` and the `kga` package are imported by the generator but used in no cell; hashing them is optional.

## Evidence for the eight checks

**1. Adapters (*read* and *run*).** `TTA_METHODS`, `_clone_for_tta` and `EVIDENCE_NAMES` are taken from the imported file; nothing is copied or altered. Compared with `run_cifar_benchmark` and `run_imagenet_benchmark`:

| Argument | Paper's grids | This runner |
|---|---|---|
| Tent | `steps, lr` | same |
| EATA | `steps, lr, num_classes` | same, 200 |
| SAR | also `sar_lr=None, freeze_layer4=False` | not passed; these are the defaults |
| mild | 10 passes, 0.001 | same |
| aggressive | 50 passes, 0.0025 (CIFAR-10-C) or 0.004 (ImageNet-C) | S1 or S2 |
| stream | 4 batches (CIFAR-10-C), 8 (ImageNet-C) | 4 |

The real `main()` was run with stubs in place of models and adapters. All 864 calls for S1 and for S2 had these arguments, four batches of 16 or 8, and contiguous leaf tensors that require a gradient.

**2. Streams and pools (*run*).** A second implementation was written from protocol 3.2, 3.6 and 4.2 to 4.4. For all 288 confirmatory and 18 pilot conditions it gave the same seed, dominant class, stream (in order) and pool as `build_condition`. No error occurred, and two calls gave identical indices. In every condition the pool has 400 distinct images and shares none with the stream or with the dominant half; dominant images come only from that half; the other images of imbalanced streams are not repeated. All 306 seeds differ.

| Composition | Batch | Images of the dominant class | Fewest distinct images, confirmatory | Pilot |
|---|---|---|---|---|
| iid | 16 / 8 | none | 64 / 32 | 64 / 32 |
| imbalanced | 16 / 8 | 54 of 64 / 27 of 32 | 15 / 10 | 23 / 13 |
| single_class | 16 / 8 | 64 of 64 / 32 of 32 | 5 / 5 | 7 / 5 |

The smallest confirmatory number is 5, for example in `graphic|b8|single_class|aggressive|r0`. This agrees with protocol 8.3.
The caches of the 12 confirmatory types were built with `prepare_images.py`. For all 15 types, ids and labels equal the kept list. For 210 images, a separate decode with torchvision's `Resize(256)` and `CenterCrop(224)` gave identical pixels.

**3. Order, shards, restart (*run*, stubs).** The plan is the full crossing of 288 conditions, all r0 first, then by type and name; it contains no development type. Shards for N = 1, 2, 3 and 5 divide the plan without overlap. A run interrupted after 100 cells resumed with the other 764 and gave 864 distinct records in the order of an uninterrupted run, with the same streams and pools. A third start computed nothing. The exceptions are in F3.

**4. Scoring.** *Read:* frozen logits are computed in evaluation mode with stored statistics. The adapted logits come from one batch of 400 in training mode with no stored statistics. `acc_on` uses chunks of 512, so it also scores 400 images in one batch; `evidence_vector` calls `eval()`, but layers without stored statistics still use the batch, so its logits are of the same kind. a_bn comes from `_clone_for_tta` with no optimizer step, on the same pool. n10 and n01 are counted correctly.
*Run:* on 20 sets of invented logits, all 11 features equal `evidence_vector` exactly (difference 0), and the frozen accuracy formula equals `acc_on`.

**5. Lock (*run*).** Without `--lock` the runner stops and creates no output file. It stops if the hash of the runner, generator, kept list or weights is wrong or absent. The variant is read from the lock; a missing or unknown one gives an error before any record. See F2 for what is not covered. The loading-check and pilot values are not checked by the runner; protocol 9.2 leaves them to the person who writes the lock.

**6. Gradient guard (*read*).** It uses the same weights, `Masked` wrapper, `_clone_for_tta` and adapted parameters as the cells, and the same input form (contiguous leaf that requires a gradient), with plain mean entropy as in Tent's first step and EATA's Fisher step. It does not test filtered losses, later weights, SAR's second pass or batch size 8.
Marking the batches cannot affect anything else. The optimizers hold only BatchNorm weights and biases. SAR's gradient norm, EATA's Fisher term and penalty, and `update_norm` run over the same list. No adapter reads or changes the input or its gradient; that gradient accumulates in `xb.grad` across passes and adapters and is never used. The size of the defect and the 0.2% agreement are the authors' measurements and were not repeated.

**7. Records (*run*).** The 29 fields equal protocol 3.11, in the same order. Image ids are relative. No absolute path or user name was found in stub records, in the code, in the two JSON files or in the protocol. No field holds a machine name.

**8. Other sources of difference.** None found in the code. Two things could not be tested without a model: whether repeated GPU runs give bit-identical logits (this matters only for a restart within a condition, where the frozen logits are computed again), and whether the GPU forward pass with pool statistics agrees with the CPU.

## Fixes tested

F1, F2 and F3 were applied to a copy outside the repository, and the stub test was repeated. Wrong or absent new hashes and the reversed class index are refused; both damaged files are repaired without loss or duplicates; a second process is refused; after a change of variant nothing is written; the normal run gives the same 864 cells in the same order.
When the runner is changed, keep the pilot's version and show by a diff that `build_condition`, `features_from_logits` and the cell loop are unchanged.

## SHA-256 of the checked pixel cache, for the lock

```
f0dd2df195ad07d2c1e1b1ebfbd1243a5f5f058305b964896763b9fccf8a3cfe  art.npy
6b1c47e3b4c00c5a8b6d54e757e83a4871e8240cb72836574d0bc3b187c656f9  cartoon.npy
be74f2d4bf6739f9b2ffb3454e785cfa37388c4acb4fd59e313ee7b01d58c5c9  deviantart.npy
ad5fb689f3115f27b303536db676454b59a047279ed512976464a80889408e63  embroidery.npy
7fb2f331a57ff40e9b0dcadacdf9fa4b238cad10220eb3e3c20f6bba1c398d6a  graffiti.npy
173a9b8a9cab5d9b7f17be9cfd6e9eaea8f0bae16f12ef43c3615d2c759c3fb1  graphic.npy
136003dbd8c0fbbf7006ae4c1db1a1dc63661d5989b29de4e99b3b1beab09c4e  misc.npy
acfed0f3524351bcbceecc1b18408a1891ff11a6001ede4620a35a92a7c33ee5  origami.npy
3c01e0de02e35b3565f32b672e9fe6c290042bd3001e92d5a73534f173dbbeb9  painting.npy
d6e4ae4ffc28749372df1807b446a40e6ef90f0b14d7c858dc30e3fd6789684b  sculpture.npy
1855a8a86cb31ddba927d61394f4b8fac5052bd7ef47b0a249c45f90a1f82fed  sketch.npy
c16b642c440c991825f015d256f9d0c828a3a4628dd9a79ca6bd98608b7ff542  sticker.npy
765bdb8f47787201d0f34cc839f5d94ebac40f457df7907cc45f1f3626b01f41  tattoo.npy
ebff79361c4b8dcc785838629381669031b1675ae32bac50960da3f2e43d3149  toy.npy
07db9b2215002b5a881c46987f045065433c5c9b2db275fcf11d7ce73c858065  videogame.npy
```
