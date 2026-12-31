# Review of the code, 28 December 2026

Two reviewers read the code of the run and of the analysis. No CIFAR-100-C cell of the run had been computed. Every finding was checked against the code. **All "must" and all "should" findings were right and are fixed.** All notes are fixed too, except where the table says something else. Where a fix differs from what was proposed, the reason is given.

## 1. Findings about the analysis

| Finding | What was done |
|---|---|
| **Must.** The origin of the extra units was not checked, and their code was stored nowhere | Every line of `extras_done.jsonl` now holds the SHA-256 of the eight code files that made the unit (`run_extras.py`). The analysis compares them with the uploaded code zip and refuses a difference. Every row is checked: benchmark, model, stream seed, NVIDIA GPU, "invented" mark, the right loss for `poem` and `poem_basic`, and a session with a passed gradient check for this model. AETTA rows hold the session only, so only that is checked. Runs with a loss that was not finite are named in the notes. One test changes each field once |
| **Should.** POEM at six rates was missing in `RESULTS.md` and in the sentences for the paper | The table stands in `RESULTS.md`. `paper_sentences.tex` has one sentence for severity 5 and one for severity 1 with both losses at all six rates. The test now looks into both files separately |
| **Should.** The cache did not notice a new zip with the same name | The key now holds the SHA-256 of all opened zips and of every code file, also the imported ones |
| **Should.** The column on the regret held another loss for the margins tuned with harm weight 5 and 20 | The column holds the regret. A new last column shows the loss with the tuned weight, for the rule and for the gate, with the interval. The note says that the reading of these rows rests on it |
| **Should.** A missing code zip or checksum file was skipped without a word | The analysis refuses in both cases. A wrong SHA-256 of an image file is now a refusal, not a warning |
| **Should.** One failed session would have blocked the results of all others | Only sessions that made at least one packed job are judged (self-test, checks 4b and 7). Failures of other sessions are named as warnings |
| **Note.** `METHODS.md` said two things about AETTA | Corrected before the zip was built |
| **Note.** "The delay stops every step" was said for all conditions without a step | Conditions with batch 200 and no step are counted separately and get their own sentence |
| **Note.** A cell without finite features could be separated from its repeat in the group folds | Such a cell now stands in the fold that scores its repeat |
| **Note.** The number of labeled cells on each side was not stated | Both table notes say it |

## 2. Findings about the run

| Finding | What was done |
|---|---|
| **Must.** Notebooks, README and code zip did not exist | Built: five notebooks, `README_COLAB.md`, `cifar100c_code.zip` (with `MANIFEST.json`). The long-run cell only prints when the run is not complete, so the last cell is always reached |
| **Must.** A Drive outage of 80 seconds ended the session | A Drive that does not answer never stops the computing. Only the last copy must succeed (60 tries, 30 seconds apart). After such a stop the notebook starts the run again, at most 5 times. Little space gives a warning; below 1 GB the run stops |
| **Must.** A failure of the second model stopped everything | Training and source pass are tried twice. Then the run goes on with the first model, and `READY.json` names the failed one. A failure of the first model still stops. *Two tries, not three:* the training is repeatable, so the same fault would come back, and three sessions wait meanwhile |
| **Must.** One download without a retry | 30 tries that go on where the download stopped, with a limit for connections that stand still. CIFAR-100: 5 tries. The whole program is started up to 3 times |
| **Must.** Session A could wait for itself | Session A always uses `get`. An archive of another size or a damaged archive on Drive is replaced. The waiting line says when session A was last seen |
| **Must.** A model counted as trained without its checkpoints | Model and checkpoints must be there with the right SHA-256. **Found while fixing:** outputs made with the lost model could have been mixed with the newly trained one. They now carry the SHA-256 of their model and are made again if it differs |
| **Must.** FINISH took a list that could not be read for "not run" | Five tries, then it stops and packs nothing. Damaged or missing files are tried again before they are called missing |
| **Should.** Wait of 15 minutes after a disconnect, by hand | `begin` waits by itself and says how long. A new sign of life of the old session stops it |
| **Should.** A failed check 4b could be passed by running the cell again | It stops every time. Another error (Drive) is tried once more |
| **Should.** A lost connection to Drive could look like a normal folder | A file `connected.txt` (or the code zip) must be in the folder before anything is written |
| **Should.** Five notebooks wrote the same zips | A to D only copy and list. FINISH packs. `PACK_AT_END = True` brings the old behaviour back. This is **a change of point (f) of the amendment**, entered in `PLAN.md` |
| **Should.** Files still on the way to Drive when a machine is closed | The last cell calls `drive.flush_and_unmount()` and then says that the notebook can be closed. Giving the machine back is a setting, off by default |
| **Should.** No other session could take over a job of session C | A full job name is accepted in every notebook |
| **Should.** POEM would have finished late in session B | R5p for stream seeds 2, 3, 4 moved to session A. Estimated end of all POEM parts: about 5.2 hours after the start of the long run in both sessions (was 6.6) |
| **Should.** Failed programs were started again at once | Pauses of 30 and 180 seconds, and one more try after all other jobs |
| **Should.** Upload the images from the Mac | In the README. Tested with the two real archives |
| **Should.** Replacing the code zip during the run | Said in the README, in every notebook and in the error message. A session without finished work stops, one with finished work gets a warning |
| **Note.** Bringing back many small files without a message | Eight at a time, with a progress line |
| **Note.** Clock times in the timing table | Added, with 40 seconds for each start (a guess) |
| **Note.** Advice for the night | In the README |

## 3. What was tested after the fixes (an Apple computer (processor only), processor, PyTorch 2.5.1)

- **Unit tests:** run code 118 of 118 (`test_out/pytest.log`), analysis 80 of 80 (`test_out/analysis_tests.log`). New tests cover: Drive away during the jobs, a lost connection, Drive almost full, a job that fails three times, a failed second and a failed first model, lost checkpoints, a lost session and a living one, lists that cannot be read, a download that breaks off, a damaged archive.
- **Four sessions at the same time** on invented images with a very small network (`test_out/rehearsal.log`), with the first version of the fixed code: B, C and D waited for A; all programs of A were killed and A went on; the machine of D was lost, and a second one waited and took over by itself (the 15 minutes were simulated). All jobs of all 15 parts were complete.
- **The notebooks:** valid nbformat 4, no stored outputs, every cell compiles, A to D differ only in the letter and the title. Their code was run from top to bottom as plain programs on invented images, with a stand-in for `google.colab` and a folder for Drive: first A and B together (`test_out/notebooks_A_B.log`), then, with the code zip that is delivered, A, C and D together, A a second time, and FINISH (`test_out/notebooks_A_C_D.log`, `notebook_A_output.log`).
- **Format:** `check_run_format.py` accepts the zips of the rehearsal and of the notebooks, also the new field `code`.
- **Real image archives:** `get`, `check` and `wait` were run with the two real archives in a folder that stood for `data` on Drive. All 19 files have the published SHA-256.
- **Real CIFAR-100-C, both real networks, 100 classes** (`test_out/real_check100.log`): the 19 image files passed the check; both networks were trained for 20 epochs on 500 images only; then one condition of one block (batch 8), POEM, AETTA from the stored weights for both, one long stream of 64 images for the ResNet-18, and FINISH. The training losses are those of the test before the review. The warning in this log about different code files is right: `PLAN.md` got its last entry while the test was running. For the same reason `check_run_format.py` names one fault in these zips: the SHA-256 of `PLAN.md` of the first grid job. It names no other. This test was not repeated with an unchanged `PLAN.md` (it takes 36 minutes). The second real check, `real_run100.py` (interrupted training and an interrupted block with batch 200), was not repeated after the fixes; the rehearsals cover these interruptions on invented images only

Not run in a notebook here: `drive.mount`, the downloads, the hardware cell with a GPU, `TEST_ONLY = True` with real images.

## 4. What remains untested

**Only the real run on Colab can show this:**

- anything on an NVIDIA GPU: the speed, the memory, the gradient check, the results in every bit
- the full training of 100 epochs, for both networks. The held-out accuracy is not known. If the VGG-16 fails, the run goes on without it
- Google Drive as Colab connects it: how free space is reported, how fast files of one machine show up on another, what a lost connection looks like, whether `flush_and_unmount` waits long enough, whether replaced files fill the trash
- the download from Zenodo and from the CIFAR server (the programs for it were tested with a stand-in; the unpacking and all checksums with the real archives)
- whether Colab gives four G4 machines at the same time, and whether the compute units last. The notebooks ask for the "G4" in their settings; the name that Colab uses inside the file was not checked, so the README asks to look at it by hand
- batch 200 with the aggressive strength, a long stream of full length, R5x and R6 on **real** images (all ran on invented images)
- the time of a night of about 10 hours: the longest test took some minutes

**Known limits:** a Colab notebook does not start again by itself after a disconnect. The main grid of the first model is split over sessions A, B and C, so the main result needs all three of them, or more time.
