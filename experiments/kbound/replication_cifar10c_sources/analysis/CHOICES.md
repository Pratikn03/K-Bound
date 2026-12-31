# Choices the protocol leaves open

Protocol: `../protocol/PROTOCOL_v2.md`. Statement 0.4 says: report all versions, and let the least favourable verdict count.
Points 1, 6, 18 and 21 were changed, and 30 to 32 added, after the independent review (`REVIEW.md`).
All choices were made on the saved records of M0, on constructed data and on the text. No record of M101 or M102 was seen.

## A. Choices that can change a verdict: all versions are computed

The versions of 2 and 5 are combined (4 readings). Each reading gives verdicts for M101, M102 and, by 5.3, for both together. The
least favourable one is shown. `analysis.json` holds all of them.

1. **Zero and the limits.** No longer open. Regrets, gaps, signs of B, type sums, the sign-flip test and the limits are computed in whole
   images of the 2,000, as integers or exact fractions. The stored accuracies are 32-bit numbers, off by up to 3e-8, so exact ties were
   decided by noise before. A record whose accuracy is further than 1e-6 from k/2000 is refused. Fits, radii and inclusion use the stored B.
2. **Exposure limit under a stopped run (5.2, 2.11).** "Counts are compared with limits scaled by the share of stream seeds" may or may
   not include the 50 cells with B <= 0. Both versions are computed. For a complete run they are the same.
3. **Order from favourable to unfavourable.** Replicated, partly replicated, not testable, contradictory, not replicated. The
   protocol gives no order for the middle ones. 5.2 says "not testable" is not a success; 6.2 treats "contradictory" like "not replicated".
4. **Stopped run: when the cap "not better than partly replicated" applies.** It is applied after M101 and M102 are combined. Otherwise
   "replicated" against "not replicated" would become "partly replicated" instead of "contradictory".
   The cap is also applied to the wording of 5.5, which then cannot be better than "carried over in part".
5. **Simple gates on a cell with a non-finite feature (2.10, H11).** Version "own": a gate that does not use the damaged feature
   decides as usual; otherwise it keeps the frozen model. Version "frozen": every gate keeps the frozen model there.
   In both versions such cells do not calibrate the drift/KL and ATC-style gates. Without such cells the versions are the same.
6. **Order of the fitting rows in T0 and T1 (4.5, 5.5).** The regressor draws subsamples, so the order of its rows matters, and the
   protocol does not give it. Version "grid": order of the grid, as in design D2 of the paper. Version "hash": order of the hash, as in the paper's
   cross-fit. The reference in 5.5 (T0 on the saved records: 90.7 / 89.8 / 91.0) agrees with "grid" (90.65 / 89.77 / 91.02) and not with
   "hash" (90.83 / 90.74 / 91.67). The tables show "grid". The wording of 5.5 is the less favourable one of the two.
   T2 and T3 enter no verdict and are computed in both orders too; T3 and T4 stack the checkpoints in the order M0, M101, M102.
   **Exception:** T4 is computed in the order of the grid only. It has no split, and the protocol names no salt for it, so a hash order would
   need a further invention. `VERDICTS.md` says so and gives the largest difference in inclusion between the orders for T0 to T3.

## B. Choices settled by the text or by a reference value: one version

7. **Names in the salts of 4.5.** `<A>` and `<C>` are M0, M101, M102, as in the protocol's own list of pairs. With the bundle's name
   "original" T0 gives 90.14 / 91.06 / 92.64, which does not agree with 5.5.
8. **Scaled limits (2.11).** H5: at most 5 x share is "replicated", more than 21 x share is "not replicated". The table says "6 to 21"
   and "22 or more"; scaled, these leave a gap between 21 x share and 22 x share, which counts as "not replicated".
   The limits of H6 (half to twice the reference) and H9 (5 false ADAPT), and the 6 false ADAPT of 5.5, are scaled in the same way.
9. **Development stream seed when M0c lacks a seed (2.11, 4.5).** The next analysed stream seed in cyclic order that every source has.
   If M0c is complete this is exactly S' of 4.5.
10. **Shares and limits.** Inclusion is compared as an exact fraction, so 1,512 of 2,160 is exactly 70.0%. Limits belong to the better side
    where the table says "at least", "at most", "or less" or "to". Limits of "size kept" are included.
11. **"ADAPT as a share of the cells with B > 0" (4.2).** The number of ADAPT divided by the number of cells with B > 0, as in H5. The share of
    the cells with B > 0 that are adapted is given beside it.
12. **H9, partly replicated.** Read as written: inclusion at least 80.0% and at least 10 points above U1. False ADAPT and regret do not matter there.
13. **H6, reference.** The published counts 88 / 70 / 142, as printed in 5.1, not 94 / 67 / 145 of this software.

## C. Choices without influence on a verdict

14. **Order of the cells.** By stream seed and then by grid, whatever the order in the file. The saved files have this order.
15. **Environment (2.4).** GPU name with the versions of Python, PyTorch, CUDA, cuDNN, torchvision and NumPy. A difference in any of them
    makes another environment.
16. **"Conditions" in 2.4 (c).** Three counts are given: stream seed x condition (2,160), these with the adapter (6,480), and condition names (432).
17. **Same sign of B (4.6).** Two shares: same sign with zero as its own sign, and same side of the limit used for false ADAPT (B > 0 or not).
18. **Identical B (4.7).** The same benefit in whole images. "Off by more than 2 pp" is also counted in whole images: 40 images are not more than
    2 pp. The check in the bundle compares the stored numbers, so its counts can differ a little at exact ties.
19. **Intervals for U1-U3 and T0-T4.** 4.3 names seeds for the primary gaps only. The same seeds are used here. Holm covers only the six primary gaps.
20. **Signed prediction error (4.5).** Prediction minus B.
21. **Ranges for transfer (4.6).** T0, T3 and T4 have one value per target. T1 and T2 have two sources per target: the ranges are over the ordered pairs,
    once over all six and once over the four with target M101 or M102. If pairs are missing, the ranges are over those computed.
22. **Mean radius with non-finite cells.** Mean over the cells that have a radius.
23. **Fold assignments (4.8).** For M0c, M101 and M102. For M0s they are in the paper already.

## D. Places where the protocol is unclear, or cannot be followed as written

24. **The form of the stop entry is not given.** 2.9 asks for a "signed-off stop entry" in `AMENDMENTS.md`. `README.md` defines a form that a program
    can read. The program cannot check that the entry was written before any outcome was seen; it asks for the sentence that says so.
25. **0.3 against 2.9.** Completeness can only be proven by reading the records. The program first reads the status in `MANIFEST.json` (or the list
    of files), then checks freeze and stop entry, and only then reads the records. Its refusals name cells and never an outcome.
26. **T0 for Tent in 5.5.** The program finds 1,958 of 2,160 = 90.648%, which rounds to 90.6. The protocol prints 90.7. The likely
    reason is rounding twice (90.648, 90.65, 90.7). This was not confirmed with the reviewer. T0 is not part of gate G4.
27. **7.1 names the commands `check` and `run`.** The program has the modes in `README.md` instead.
28. **3.3, NOT_CLOSE.** After NOT_CLOSE, going on needs a dated amendment. The program reports the status and says so. It cannot tell whether an amendment covers it.
29. **4.7, "names the records concerned".** Read as the cells whose KGA action differs between M0c and M0s. They are listed in the JSON file.
30. **5.5 in a stopped run with missing pairs.** If a computed pair is below 80.0% the wording is "did not carry over", because one pair is enough for it.
    Otherwise it is "not stated". The computed pairs are shown in both cases.
31. **4.7 in a stopped run.** "Another verdict" is judged before the cap of 2.11, so that the cap cannot hide a change. The verdicts are printed with cap and
    label. With fewer than two stream seeds of M0c no verdicts are compared.
32. **Reports of the gates.** A failed or missing report does not stop the program; it is printed. The files `self_test.json` and `check_short_test.json` hold the
    last test only, because the notebook overwrites them. The results of earlier machines are not in the results folder.
