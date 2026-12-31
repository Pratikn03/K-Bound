# How to run the 15-type grid on Google Colab

You need two files: `colab_bundle_15types.zip` and `KBound_15types_colab.ipynb`. You bring back one file: `kbound_15types_results.zip`.

## Prepare (once)

1. Open Google Drive. Make sure you have about 4 GB of free space.
2. In "My Drive", create a folder named `kbound_rerun_15types`.
3. Upload `colab_bundle_15types.zip` into that folder. Do not unpack it.
4. Upload `KBound_15types_colab.ipynb` into the same folder.
5. Double-click the notebook. It opens in Colab. If it does not, right-click it and choose "Open with", then "Google Colaboratory".

## Choose the machine

6. In the menu, choose "Runtime", then "Change runtime type".
7. Choose the best GPU on offer: H100 or A100 if offered, otherwise L4, otherwise T4.
8. Switch "High-RAM" on. Choose "Save".

## Start

9. If you gave the Drive folder another name, change `DRIVE_FOLDER` in the first cell. Change nothing else.
10. In the menu, choose "Runtime", then "Run all".
11. Google asks for permission to use your Drive. Allow it. After that the notebook needs no more input.
12. The first run downloads about 3 GB of images. This can take from a few minutes to more than an hour.
13. The notebook then checks the files, the gradients of the GPU, 24 first cells against the original run, the speed, and a small rehearsal. It repeats the gradient check and the first cells on every new Colab machine; that is intended.
14. If a check fails, the notebook stops and says why. Copy that message and the lines above it, and bring them back.

## How long it takes

15. This has not been measured in advance. The timing cell prints "EXPECTED TIME FOR THE WHOLE RUN" for the GPU you got. Trust that number.
16. The run has 4,050 cells. It works on up to five stream seeds side by side.

## While it runs

17. Keep the browser tab open and the computer awake.
18. The long-run cell shows every minute which jobs are running, the cells done, the cells per hour and the time left. It shows no results; that is intended.
19. To look at the full monitor, press the stop button of the long-run cell. The run goes on in the background. Run the cell that begins with "Monitor". Then run the long-run cell again, so that Colab sees the notebook is in use.
20. Do not open the notebook in a second window or a second session at the same time.
21. If you also run another K-Bound notebook, give it its own Colab session. The two use different Drive folders and do not disturb each other.

## If Colab disconnects

22. Reconnect, check that the GPU is still chosen, and choose "Runtime", "Run all" again.
23. Finished work is kept and skipped. Results are copied to Drive every two minutes, so at most the last few minutes are computed again.
24. Try to choose the same type of GPU as before. Another type also works. Each record says which GPU made it.
25. Do this as often as needed until the last cell says "FINISHED".

## To stop on purpose

26. Choose "Runtime", "Disconnect and delete runtime". Everything up to the last few minutes is on Drive.

## At the end

27. The last cell prints:

        FINISHED. All 4050 records are there.
        Bring back this one file: .../kbound_rerun_15types/results/kbound_15types_results.zip

28. Your browser also downloads this zip. If it does not, take it from the folder `results` inside your Drive folder.
29. Bring back this one file: `kbound_15types_results.zip`. It contains all records, logs and check reports.
30. Do not delete the Drive folder until the zip has been checked.

## If something goes wrong

31. "Image files are missing": the download failed. Try "Run all" again later. You can also put the files on Drive yourself; the message says which files and where.
32. "these files are not the ones of the original study": do what the message says, once. If it comes back, bring back the message.
33. "NOT_SAME": the model before adaptation does not behave as in the original run. Do not go on. Bring back the message, or the zip if there is one.
34. "NOT FINISHED YET": choose "Run all" again. "NOT COMPLETE": do not choose "Run all" again; bring back the zip.
35. "A job stopped with an error" that comes back after "Run all": run the last cell and bring back the zip. The logs are inside.
36. "Another Colab session seems to be writing": close the other session, then choose "Run all" again.
37. "WARNING: nothing has been copied to Drive": free space on Drive, or press the stop button of the long-run cell, run the second cell again, then the long-run cell. The run itself goes on meanwhile.
38. "colab_bundle_15types.zip is damaged": the upload was cut off. Upload the zip again, then choose "Run all".
