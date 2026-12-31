# How to run the CIFAR-100-C benchmark on Google Colab

You start four notebooks at the same time: A, B, C and D. Each one runs on its own machine and does its own part of the work. A fifth notebook, FINISH, packs the results. `PLAN.md` says what is computed, `METHODS.md` explains the methods.

## What to upload

1. In Google Drive, in "My Drive", make a folder with the name `kbound_cifar100c`.
2. Upload into it: `cifar100c_code.zip` (do not unpack it) and the five notebooks `KBound_cifar100c_A.ipynb`, `_B`, `_C`, `_D`, `_FINISH`.
3. You need **15 GB of free space** on Drive. The images count as part of this. Empty the trash of Drive too.
4. **To save time:** make a folder `data` inside `kbound_cifar100c` and upload the two image archives from your computer:
   - `cifar-100-python.tar.gz` (169 MB), from `experiments/kbound/cifar/_download_cifar100`
   - `CIFAR-100-C.tar` (2.9 GB), from `experiments/kbound/cifar/_download_cifar100c`

   Session A then downloads nothing. This step is not needed: without these files session A downloads them itself. If the large upload is not finished when you want to start, stop it, delete the file if it is there, and let session A download it.

**After session A has started, never replace `cifar100c_code.zip`.** A run with two versions of the code cannot be used.

## Start

5. Open `KBound_cifar100c_A.ipynb` with a double-click. If Colab does not open, right-click it and choose "Open with", "Google Colaboratory".
6. Choose "Runtime", "Change runtime type". Choose the GPU **G4** and switch **High-RAM** on. Save. Check this in every notebook.
7. Choose "Runtime", "Run all". Google asks for permission to use your Drive. Allow it.
8. Open B, C and D in new browser tabs and do steps 6 and 7 there too. You can do this at once. They print "Waiting for session A" once a minute until A has stored the images and the models. That is normal.
9. Stay until every notebook shows its GPU and session A shows training epochs.
10. Look at "Runtime", "View resources" for your compute units. Four machines use them four times as fast. If they run out, Colab stops the machines.
11. Check all four notebooks again after the timing tables have appeared. The table shows for each job at what time it should be finished. If a notebook says "disconnected", choose "Reconnect", then "Run all".

Keep the computer awake and the four tabs open if you can. Nothing in Colab starts a notebook again by itself after a disconnect.

**If Colab does not give you four machines:**

| Machines | What to start |
|---|---|
| 3 | A, B, C. Start D when one of them is finished |
| 2 | A and B. Then C, then D |
| C never starts | When another notebook is finished: write `JOBS = ["R1_resnet18_s201_seed4"]` into its first cell and choose "Run all". This job is needed for the main result. Do this only while C is not running |

## How long it takes

12. This was **not measured** on the G4 machine. The estimate comes from an earlier run on this type of machine and can be wrong by a third or more:

| | Hours after the start of the long run |
|---|---|
| Main grid of the first model complete (A, B and C) | about 3.2 |
| POEM complete (A and B) | about 5.2 |
| Second model on three stream seeds (C and D) | about 3.2 |
| Everything | about 9 to 11 |

   Before that, session A needs about 1 to 2 hours for images, training and checks (less if you uploaded the images), and the other sessions wait. Trust the table that the timing cell prints.

## Collecting the results

13. Open `KBound_cifar100c_FINISH.ipynb` when the other notebooks are finished; it takes about one hour. Choose "Runtime", "Change runtime type", "CPU". Then "Run all".
14. It lists what is complete and what is missing, and packs what is complete. You can run it at any time and again later, also while A to D are working. Jobs that are not complete are reported as "not run".
15. **Download all archives of the same FINISH run.** They belong together; zips of two different FINISH runs do not fit:
   - `kbound_cifar100c_results.zip` (small; the browser downloads it by itself)
   - `kbound_cifar100c_predictions_resnet18_s201.zip` (up to about 1 GB)
   - `kbound_cifar100c_predictions_vgg16bn_s202.zip` (up to about 0.8 GB; only if jobs of the second model are complete)

   The large ones lie in the Drive folder. Do not close FINISH before it says "Everything is on Google Drive now".
16. Do not delete the Drive folder until the zips have been checked.

## If Colab disconnects

17. Reconnect, check that the GPU is still G4, and choose "Run all". Finished work is kept. At most the block that was being computed is lost, a few minutes of work.
18. On a new machine the notebook may say "The last session with this letter ended a short time ago. Going on by itself in N minutes." Let it wait. It takes 15 minutes at most.
19. Never open the same letter twice at the same time.

## A rehearsal (not needed)

20. Set `TEST_ONLY = True` in the first cell of A and choose "Run all". It should take about ten minutes, plus the time for the images. It uses the folder `test_only`, so it does not touch the real run. The images it loads are kept for the real run. Set it back to `False` afterwards. If you do it on a machine that you want to use for the real run, that is fine.

## What the messages mean

| Message | What to do |
|---|---|
| Waiting for session A | Normal in B, C, D. If it goes on for more than about two hours, look at session A |
| B, C or D still waits, although A said "Sessions B to D can go on now" more than 10 minutes ago | In that notebook: "Runtime", "Disconnect and delete runtime", then "Run all". A new connection to Drive shows the files |
| Session A gave its last sign of life ... minutes ago | Open A and choose "Run all" |
| cifar100c_code.zip was not found | The folder name or the place is not right. See steps 1 and 2 |
| this runtime has no GPU | Step 6, then "Run all" |
| only ... GB are free on Google Drive | Make space, empty the trash of Drive, then "Run all" |
| Another Colab session with the same letter seems to be running | Close the other one, then "Run all" |
| Google Drive is not connected; nothing has been copied to Drive for ... minutes | The computing goes on. Press the stop button of the long-run cell, run the second cell (it connects Drive), then the long-run cell again. Do not close the session before the warning is gone |
| The training of vgg16bn_s202 DID NOT SUCCEED | The run goes on with the first model. Keep the message. Session D then says it has nothing to do; that is right |
| The training (or the source pass) of resnet18_s201 did not succeed | Nothing can run. Keep the message; the run cannot be continued |
| this machine did not pass the gradient check | This machine must not be used. "Runtime", "Disconnect and delete runtime", then "Run all" gives another one |
| SELF-TEST FAILED | Do not go on with this machine. Keep the message. The other sessions are not affected |
| this session does not reproduce the stored cells | The same. Keep the message |
| this is not the code zip that session A used | Put the right `cifar100c_code.zip` into the Drive folder, then "Run all" |
| these image files are not the published ones; wrong MD5 | Do what the message says. Only session A can fill the folder `data` |
| NOT ALL JOBS OF THIS SESSION ARE FINISHED | "Run all" again. If it stops at the same place, keep the message; it names the cause |
| Another machine is packing the results at this moment | Run the cell again in 10 minutes |
| Google Drive did not give all lists of finished work | Run the cell again |
| WRONG in ... (FINISH) | A finished job has a damaged file. It is left out. Keep the list |
