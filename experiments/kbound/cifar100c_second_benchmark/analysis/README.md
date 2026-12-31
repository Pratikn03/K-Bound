# Analysis of the CIFAR-100-C run

Written 28 December 2026, before any result of the run existed. Changed the same day, about 19:00, for the run in several Colab sessions
(amendment and corrections at the end of `../PLAN.md`). The rules are those of `../PLAN.md` and `../METHODS.md`. This file says how to run the
program and which choices it makes where the plan leaves one open.

## How to run it

Needed: Python 3.11.14 with NumPy 2.3.5, SciPy 1.17.1 and scikit-learn 1.9.0 (other versions are refused), the results zip, and the predictions zip of each source model that is read.

1. `python3.11 analysis/analyze_cifar100c.py --print-freeze` prints the SHA-256 of the analysis files and of every imported file. Copy the lines to the end of section G of `PLAN.md`. If a file changes later, enter the new lines.
2. `python3.11 analysis/analyze_cifar100c.py --print-entry --results kbound_cifar100c_results.zip` shows which jobs are complete and prints the line on this reading. It opens no score. Copy the line to the very end of `PLAN.md`. It looks like this (one line; each run part is named once):

   `READING 1 | 2026-12-29 | finished: R0, R1, R1p, R5, R5p, R2 | still to be run: none | not run: R5x, R1a, R7, R3, R6, R2p, R7p, R2a, R7a | stream seeds: resnet18_s201 = 0 1 2 3 4; vgg16bn_s202 = 0 1 2`

   **Parts under "not run" are given up. They cannot come back in a later entry.** To keep a part open, name it: `--print-entry --later R5x R1a ...`. If R7 stays open, the second source model cannot be read yet (`PLAN.md`, A3).
3. Run (the zips may be anywhere):

   `python3.11 analysis/analyze_cifar100c.py --results kbound_cifar100c_results.zip --predictions kbound_cifar100c_predictions_*.zip --out results_reading_1 --workers 8 --cache FOLDER`

   For the gate analysis only, add `--gate-only` and another `--out` folder. Then only Part A is computed (the gate, the simpler rules, the eleven results). With the same `--cache` folder the full analysis does not compute it again.

With `--cache` an interrupted analysis goes on where it stopped. The cache knows the content of the zips and of all code files, so the same folder can be used again with new zips. Outputs are never overwritten.

**Outputs:** `RESULTS.md` (main tables), `RESULTS_ALL_TABLES.md`, `analysis.json` (every number), `tables/*.tex`, `paper_sentences.tex`.

**What is analysed.** A run part is analysed only if all its jobs are complete. Every other part is named as not run, and no table holds a number of it. One exception (amendment, after point g): R1 may be read with some of its stream seeds, if the entry names them. Then every verdict is marked "provisional", and so is every table.

**One set of zips for all sessions.** Records stand where section F puts them. Reports of a session stand under `sessions/<A to D>/reports/`. Each session that made at least one packed job needs a passed self-test, a passed check 7 and 4b, and a passed gradient check for the models of its jobs. Failed checks of other sessions are named in `RESULTS.md` and stop nothing.
The uploaded code zip must lie in `../colab/cifar100c_code.zip`, and `../CIFAR100C_FILE_CHECKSUMS.json` must be there: the hashes of the code (grid jobs and extra units) and of the image files are compared with them.

**Part C** follows the line "> Part C: ..." at the top of the plan **inside the results zip**. Only "confirmed by the authors on", followed by a date, switches it on. It now says "not confirmed", so Part C is not computed.

**Before the run:** `python3.11 analysis/check_run_format.py --results ... --predictions ...` takes small zips made with test settings on any device and names every difference in the format. It passed on 28 December 2026 with the zips of the rehearsal of the run code (invented images, very small network, all 15 run parts) and with zips of real CIFAR-100-C images. `../test_out/compare_formats.py` showed that every field and array of the invented zips, on which the whole analysis is tested, exists in the zips of the run code with the same type and shape.

**Rehearsal:** `python3.11 analysis/c100_invented.py --out FOLDER` makes invented zips; then run with `--invented`, and with `--fast` for small fits. Every output is marked as invented. Without `--invented` such zips are refused.

## Files

| File | Content |
|---|---|
| `analyze_cifar100c.py` | the program |
| `c100_base.py` | names and order of the grid, imports, intervals, reading rule, worker processes |
| `c100_data.py` | zips, checks 1 to 8 of section D, reading in stages |
| `c100_gate.py` | Part A |
| `c100_methods.py` | Part B |
| `c100_cag.py` | Part C |
| `c100_report.py` | tables and sentences |
| `c100_invented.py` | invented records in the format of section F |
| `check_run_format.py` | for tests before the run: do small zips of the run code have the format that this program reads? |
| `test_*.py` | tests |

Imported and not changed: `analyze_baselines.py`, `analyze_replication.py`, `rule_comparison.py`, `s7_unseen_type_designs.py`, `e1_coverage_factorial.py`, `pub_scores.py`, `kga/`.
New functions replace the old ones only where six types are written into them (loading, intervals, verdicts, transfer). The tests compare them with the old functions and stored results on the saved CIFAR-10-C records.

## Choices where the plan leaves one open

**Gate**
1. *D1 by group:* the fitting groups stand in the hash order of the groups, the cells of a group in grid order. The order matters a little, because the regressor uses random subsamples.
2. *Transfer:* the fitting rows stand in grid order, the first of the two versions of the replication analysis.
3. *H11:* cells with a feature that is not finite are treated in both ways of the replication analysis; the less favourable count is used.
4. *Joint verdict:* made from the two verdicts after the cap for provisional ones.
5. *Always freeze* uses the same bootstrap seed as the other rules (the replication analysis used another one).

**Simpler rules and thresholds**

6. *"At most 0.25% of the tuning cells"* is exact: count x 400 <= number of cells. With 231 tuning cells no false ADAPT is allowed.
7. *w\*:* in the bootstrap, "always" counts as 0 and "never" as infinity.
8. *Midpoints between two neighbouring numbers:* if the midpoint cannot be told apart from the lower number, the higher one is used.
9. *cal-10%* counts benefit below zero in the stored benefit, as in the earlier comparison. All other counts use whole images.

**Published methods**

10. *MORPHEUS-style, stream only or pool only, and forest seeds 1 to 4:* own rule and ranking cut under scheme (a). No calibrated threshold, because that needs another 1,260 sets of forests for each model.
11. *MORPHEUS-style, own rule:* the scores under (b) come from other forests than under (a), so there are two rows.
12. *Ties* in "choose one of four" go to the first action in the order frozen, Tent, EATA, SAR; with six actions: frozen, batch statistics, Tent, EATA, SAR, POEM.
13. *Bootstrap seed* of tables without a candidate: 20261258. Where types can have unequal numbers of rows, the mean of the type means is shown.
14. *H66* uses the stream seeds that are complete for both models, also for the gate next to it.
15. *POEM on clean streams:* five streams, so the range is stored and no interval is given.

**Part C** (details neither source fixes for our grid)

16. *Order of the reference domains* (it fixes the five folds and the two halves of the self-tuning): the hash order of the halves. For C1 the split number is 0; for C3 it is the number of the division.
17. *A tie in the self-tuning* that the default does not win goes to the first rule in the list.
18. *A model whose outputs are not finite:* the classifier takes the missing confidences as missing values.
19. *P-reg* is calibrated like P: the next larger threshold after the rank of the scores.

**Run in several sessions**

20. *POEM or AETTA complete for some of the analysed stream seeds only* (for example R2p but not R7p): the comparison uses these stream seeds on both sides. AETTA then has its own table.
21. *AETTA not run:* it has no row, and the sentences for the paper say so.
22. *"ATC-style" gate* of the earlier analysis: here "confidence map". The definition is the same.

## Time

Measured once on invented records of the full size (five stream seeds of both models, all parts), with 4 worker processes, on an Apple computer on which other programs were using most of the processor:
59 minutes in all. For one source model: about 7 minutes for Part A, 18 to 26 minutes for Part B. The last step, both models together, took about one minute. Memory: about 1.1 GB for the largest process.
This was the program as it stood just before the change for several sessions. The changed program was timed with small fits only (7.5 minutes for five and three stream seeds). Checking the real zips will take longer than checking the invented ones, because they are larger.
**Part C is much slower:** the form P alone needs 150 jobs of 13 fits for each model, and
one fit has about a million rows if a third of the predictions change. The computation takes many hours. Use `--cache`.
