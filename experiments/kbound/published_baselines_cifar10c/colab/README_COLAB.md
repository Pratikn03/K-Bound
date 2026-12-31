# How to run the comparison with published methods on Google Colab

This run computes the main CIFAR-10-C grid again on the original checkpoint and stores published label-free accuracy estimates with every cell. `PLAN.md` says what is computed; `METHODS.md` explains the estimates.

You need the file `colab_bundle_baselines.zip` (release file `kbound_published_baselines_colab_bundle.zip`, renamed), or the same file split into the folder `bundle_parts`, `0_prepare_bundle_baselines.ipynb` and `KBound_published_baselines_colab.ipynb`. The run produces one file: `kbound_published_baselines_results.zip`.

## Prepare (once)

1. Open Google Drive. Make sure you have about 2 GB of free space.
2. In "My Drive", create a folder named `kbound_published_baselines`. It is separate from the folders of your other runs, so this run can go on at the same time.
3. Upload the folder `bundle_parts` and the two notebooks into that folder.
   Open `0_prepare_bundle_baselines.ipynb` in Colab and choose "Runtime", "Run all". It joins the parts into `colab_bundle_baselines.zip` and must end with "READY". It needs no GPU. Then close it.
4. If you have the whole file `colab_bundle_baselines.zip`, you can upload it instead of the parts. Do not unpack it. Step 3 is then not needed, except for the main notebook.
5. Double-click `KBound_published_baselines_colab.ipynb`. It opens in Colab. If it does not, right-click it and choose "Open with", then "Google Colaboratory".

## Choose the machine

6. In the menu, choose "Runtime", then "Change runtime type".
7. Choose the best GPU on offer: A100 if it is offered, otherwise L4, otherwise T4.
8. Switch "High-RAM" on. Choose "Save".

## Start

9. If you gave the Drive folder another name, change `DRIVE_FOLDER` in the first cell. Change nothing else.
10. In the menu, choose "Runtime", then "Run all". This runs every cell from top to bottom.
11. Google asks for permission to use your Drive. Allow it. After that the notebook needs no more input.
12. The first run downloads about 3 GB of images. This can take from a few minutes to more than an hour.
13. The notebook then checks the files, the GPU, 24 cells against the original study, the speed, and a small rehearsal. On every new Colab machine it repeats the GPU check and the 24 cells; that is intended.
14. If a check fails, the notebook stops and says why. Keep that message and the lines above it.
15. The timing cell prints "WORKERS TO BE USED" and "EXPECTED TIME FOR THE WHOLE RUN". Read this number before you leave the computer.

## How long it takes

16. This run has 6,480 cells, one third of the replication run. Expect each cell to take clearly longer than there, because the estimates are computed too. AETTA alone needs 11 forward passes for the adapted model of every cell, and 11 for the frozen model of every condition. So the whole run may take more than one third of the hours of the replication run.
17. The time on Colab depends on the GPU you get. It has not been measured in advance. Trust the number from the timing cell: it is measured on your GPU with the estimates switched on, so it includes their time. The timing cell also prints which share of the time the estimates take.
18. An A100 is faster but uses up your compute units faster. Compare the expected hours with "Runtime", "View resources", which shows your units and how many you use per hour. If the units run out, Colab stops or gives you a slower GPU. If the units may not last for the whole run, that is no loss: the run goes stream seed by stream seed, and you can go on next month or on another GPU.
19. The long run is set so that its results can be repeated. This makes the GPU somewhat slower than its fastest mode. How much was not measured.

## While it runs

20. Keep the browser tab open and the computer awake.
21. The long-run cell shows every minute which jobs are running, the cells done, the cells per hour and the time left.
22. To look at the full monitor, press the stop button of the long-run cell. The run goes on in the background. Run the cell that begins with "Monitor". Then run the long-run cell again, so that Colab sees the notebook is in use.
23. Do not open the notebook in a second window or a second session at the same time.
24. Do not look into the record files before the run is complete. The rules of the comparison were fixed before the run.

## If Colab disconnects

25. Colab ends every session after some time, so expect this. Reconnect and check that the GPU is still chosen.
26. Choose "Runtime", "Run all" again.
27. Finished work is kept and skipped. Results are copied to Drive every two minutes, so at most the last few minutes are computed again.
28. Try to choose the same type of GPU as before. Another type also works. Each record says which GPU made it.
29. Do this as often as needed until the last cell says "FINISHED".

## To stop on purpose

30. Choose "Runtime", "Disconnect and delete runtime". Everything up to the last few minutes is on Drive.

## At the end

31. The last cell prints:

        FINISHED. All 6480 records are there.
        Bring back this one file: .../kbound_published_baselines/results/kbound_published_baselines_results.zip

32. Your browser also downloads this zip. If it does not, take it from the folder `results` inside your Drive folder.
33. The result is this one file: `kbound_published_baselines_results.zip`. It contains all records, logs and check reports.
    A line "score values are not finite numbers" is only a count. It is not an error.
    A line "score(s) finite in no record" is an error: an estimate failed in a whole job. "Run all" does not repair it.
34. Do not delete the Drive folder until the zip has been checked.

## If something goes wrong

35. "Image files are missing": the download failed. Try "Run all" again later. You can also put the files on Drive yourself; the message says which files and where.
36. "NOT_CLOSE": this machine gives clearly different results from the original study. Do not go on. Keep the message.
37. "NOT FINISHED YET": choose "Run all" again.
38. "A job stopped with an error" that comes back after "Run all": run the last cell. The logs are in the zip.
39. "Another Colab session seems to be writing": close the other session, then choose "Run all" again.
40. "WARNING: nothing has been copied to Drive": free space on Drive, or press the stop button of the long-run cell, run the second cell again, then the long-run cell. The run itself goes on meanwhile.
