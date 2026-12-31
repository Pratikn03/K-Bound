# How to run the replication on Google Colab

You need two files: `colab_bundle.zip` and `KBound_replication_colab.ipynb`. You bring back one file: `kbound_replication_results.zip`.

## Prepare (once)

1. Open Google Drive. Make sure you have about 2 GB of free space.
2. In "My Drive", create a folder named `kbound_replication`.
3. Upload `colab_bundle.zip` into that folder. Do not unpack it.
4. Upload `KBound_replication_colab.ipynb` into the same folder.
5. Double-click the notebook. It opens in Colab. If it does not, right-click it and choose "Open with", then "Google Colaboratory".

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
14. If a check fails, the notebook stops and says why. Copy that message and the lines above it, and bring them back.
15. The timing cell prints "WORKERS TO BE USED" and "EXPECTED TIME FOR THE WHOLE RUN". Read this number before you leave the computer.

## How long it takes

16. On the Mac, the smaller run planned there was estimated at 62 hours. This run has 19,440 cells, about 40% more.
17. The time on Colab depends on the GPU you get. It has not been measured in advance. Trust the number from the timing cell.
18. An A100 is faster but uses up your compute units faster. Compare the expected hours with "Runtime", "View resources", which shows your units and how many you use per hour. If the units run out, Colab stops or gives you a slower GPU. If the units may not last for the whole run, that is no loss: the run goes stream seed by stream seed, and you can go on next month or on another GPU.
19. The long run is set so that its results can be repeated. This makes the GPU somewhat slower than its fastest mode. How much was not measured.

## While it runs

20. Keep the browser tab open and the computer awake.
21. The long-run cell shows every minute which jobs are running, the cells done, the cells per hour and the time left.
22. To look at the full monitor, press the stop button of the long-run cell. The run goes on in the background. Run the cell that begins with "Monitor". Then run the long-run cell again, so that Colab sees the notebook is in use.
23. Do not open the notebook in a second window or a second session at the same time.
24. Do not look into the record files of the two new checkpoints before the run is complete. The study plan asks for this.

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

        FINISHED. All 19440 records are there.
        Bring back this one file: .../kbound_replication/results/kbound_replication_results.zip

32. Your browser also downloads this zip. If it does not, take it from the folder `results` inside your Drive folder.
33. Bring back this one file: `kbound_replication_results.zip`. It contains all records, logs and check reports.
34. Do not delete the Drive folder until the zip has been checked.

## If something goes wrong

35. "Image files are missing": the download failed. Try "Run all" again later. You can also put the files on Drive yourself; the message says which files and where.
36. "NOT_CLOSE": this machine gives clearly different results from the original study. Do not go on. Bring back the zip or the message.
37. "NOT FINISHED YET": choose "Run all" again.
38. "A job stopped with an error" that comes back after "Run all": run the last cell and bring back the zip. The logs are inside.
39. "Another Colab session seems to be writing": close the other session, then choose "Run all" again.
40. "WARNING: nothing has been copied to Drive": free space on Drive, or press the stop button of the long-run cell, run the second cell again, then the long-run cell. The run itself goes on meanwhile.
