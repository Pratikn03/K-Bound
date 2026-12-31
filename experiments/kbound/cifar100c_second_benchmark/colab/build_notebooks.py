"""Write the five notebooks (not part of the code zip):  python build_notebooks.py [FOLDER]

KBound_cifar100c_A.ipynb to _D.ipynb differ only in the line SESSION = "..." of the first code cell and in the title.
KBound_cifar100c_FINISH.ipynb needs no GPU.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

ROLES = {
    "A": "Session A loads the images, trains both source models and then does its own jobs. **Start this one first.**",
    "B": "Session B waits until session A has stored the images and the source models, and then does its own jobs.",
    "C": "Session C waits until session A has stored the images and the source models, and then does its own jobs.",
    "D": "Session D waits until session A has stored the images and the source models, and then does its own jobs.",
}

TITLE = """# CIFAR-100-C run, session {x}

{role}

Before you start: **Runtime > Change runtime type**, choose the GPU **G4** and switch **High-RAM** on. Then **Runtime > Run all**, and allow the use of Google Drive.
If Colab disconnects: reconnect and choose **Run all** again. Finished work is kept and skipped.
Never open the same session letter twice at the same time. After session A has started, never replace `cifar100c_code.zip`.
All steps are explained in `README_COLAB.md`."""

SETTINGS = '''# Settings. For the real run change nothing here.
SESSION = "{x}"                 # the letter of this notebook; it decides which jobs are done here
DRIVE_FOLDER = "/content/drive/MyDrive/kbound_cifar100c"   # the folder in your Google Drive that holds cifar100c_code.zip
JOBS = []                     # empty: all jobs of this session. Or some of them, such as ["R1"] or ["R1_resnet18_s201_seed4"]
SAVE_LOGITS = False           # True: also keep the outputs of all adapted models (11.5 GB more on Drive)
AETTA_IN_GRID = False         # True: compute AETTA inside the grid jobs (slower); False: as jobs of its own, later
PACK_AT_END = False           # True: the last cell also makes the zips. Normally the notebook FINISH does this
STOP_MACHINE_AT_END = False   # True: give the machine back when all jobs of this session are finished and stored
TEST_ONLY = False             # True: a short rehearsal with a few cells, in a folder of its own (test_only)
TIME_ZONE = "America/Chicago" # only for the clock times that are shown
DEVICE = "cuda"               # the NVIDIA GPU
WORK = "/content/cifar100c_work"   # working folder on the Colab machine
BENCHMARK = "cifar100c"
TEST_SETTINGS = {{"blocks": ["gaussian_noise_s1", "fog_s5"], "conditions": [0, 8, 20], "seeds": [0, 1], "aetta_passes": 2,
                 "training": {{"epochs": 20, "checkpoint_every": 1, "training_images": 4500}},
                 "long_images": 320, "long_streams": ["fog_s5", "clean_s0"]}}   # used only when TEST_ONLY is True'''

CONNECT = '''# Connects your Google Drive (Google asks for your permission once) and unpacks the code.
# If a message says that Google Drive is not connected, run this cell again.
import hashlib, importlib, json, os, shutil, subprocess, sys, time, zipfile
from google.colab import drive
os.environ["TZ"] = TIME_ZONE
time.tzset()
CODE_ZIP, CODE, DATA = os.path.join(DRIVE_FOLDER, "cifar100c_code.zip"), os.path.join(WORK, "code"), os.path.join(WORK, "data")
drive.mount("/content/drive")
if not os.path.exists(CODE_ZIP):
    drive.mount("/content/drive", force_remount=True)      # the connection may be lost, or Drive shows an old state
if not os.path.exists(CODE_ZIP):
    raise RuntimeError(f"cifar100c_code.zip was not found in {DRIVE_FOLDER}. Upload it there (do not unpack it), or correct DRIVE_FOLDER in the first cell.")

def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def code_module(name):
    # The programs of the zip that this notebook uses directly; always the unpacked version.
    sys.dont_write_bytecode = True
    if CODE not in sys.path:
        sys.path.insert(0, CODE)
    for old in ("launch_all", "package_results", "drive_store", "kb100_common"):
        sys.modules.pop(old, None)
    importlib.invalidate_caches()
    return importlib.import_module(name)

def code_is_whole():
    manifest = os.path.join(CODE, "MANIFEST.json")
    if not os.path.exists(manifest):
        return False
    with open(manifest) as f:
        known = json.load(f)
    return all(os.path.exists(os.path.join(CODE, n)) and sha256(os.path.join(CODE, n)) == h for n, h in known.items())

DRIVE = os.path.join(DRIVE_FOLDER, "test_only") if TEST_ONLY else DRIVE_FOLDER
OUT = os.path.join(WORK, "results_test" if TEST_ONLY else "results")
os.makedirs(OUT, exist_ok=True)
os.makedirs(DRIVE, exist_ok=True)
marker, fingerprint = os.path.join(WORK, "unpacked.txt"), sha256(CODE_ZIP)
same = os.path.exists(marker) and open(marker).read() == fingerprint
if not (same and code_is_whole()):
    if os.path.exists(os.path.join(CODE, "kb100_common.py")) and code_module("kb100_common").is_running(OUT, "launcher"):
        raise RuntimeError("The code zip on Drive was changed while the long run is going on. Put the old zip back, then choose Run all.")
    shutil.rmtree(CODE, ignore_errors=True)
    with zipfile.ZipFile(CODE_ZIP) as z:
        z.extractall(CODE)
    if not code_is_whole():
        raise RuntimeError("cifar100c_code.zip is damaged. Upload it again, then choose Run all.")
    with open(marker, "w") as f:
        f.write(fingerprint)

def script(name, *arguments, must_work=True):
    # Runs one program of the zip and shows its output; stops the notebook if the program reports an error.
    p = subprocess.Popen([sys.executable, "-u", "-B", os.path.join(CODE, name), *map(str, arguments)],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() and must_work:
        raise RuntimeError("This step did not succeed; the reason is written above. The notebook stops here.")
    return p.returncode
print("The code is ready. SHA-256 of the zip begins with", fingerprint[:8])'''

BEGIN = '''# Starts this session: takes its results folder on Drive, and brings back the results of earlier sessions with this letter.
# After a disconnect this cell can wait up to 15 minutes until the old session counts as ended. Let it wait.
COMMON = ["--session", SESSION, "--out", OUT, "--drive", DRIVE, "--data-root", DATA, "--data-on-drive", os.path.join(DRIVE_FOLDER, "data"),
          "--device", DEVICE, "--benchmark", BENCHMARK] + (["--jobs", *JOBS] if JOBS else [])
script("launch_all.py", "begin", *COMMON, *(["--logits"] if SAVE_LOGITS else []), *(["--aetta-in-grid"] if AETTA_IN_GRID else []),
       *(["--test", json.dumps(TEST_SETTINGS)] if TEST_ONLY else []))'''

HARDWARE = '''# Shows which GPU, how much memory and which library versions Colab gave you, and stops if there is no GPU.
script("launch_all.py", "hardware", *COMMON)'''

PREPARE = '''# Images and source models.
# Session A: takes the two image archives from the folder "data" on your Drive, or downloads them (3.1 GB); checks every file;
# trains both source models; stores everything on Drive. This is done only once.
# Sessions B, C and D: wait here, with one line a minute, until session A has stored all this. Then they copy and check it.
script("launch_all.py", "prepare", *COMMON)'''

GUARD = '''# Checks that this GPU computes the same gradients as the processor. The notebook stops here if they differ too much.
script("launch_all.py", "guard", *COMMON)'''

TIMING = '''# Timing test, a few minutes: prints the expected hours of every job of this session, and at what time it should be finished.
script("launch_all.py", "timing", *COMMON)'''

SELFTEST = '''# Self-test: a small rehearsal of what the long run does, with an interruption and the packing.
script("launch_all.py", "selftest", *COMMON)'''

RUN = '''# The long run. It works in the background; this cell shows the progress every minute.
# After a disconnect choose Run all again: it goes on where it stopped.
launch_all = code_module("launch_all")

def start_long_run():
    script("launch_all.py", "start", *COMMON, must_work=False)

start_long_run()
end = launch_all.follow(OUT, start_long_run, refresh=5 if TEST_ONLY else 60)
print("\\nEnd of the long run:", end.get("state"), "-", end.get("message"))
if end.get("state") != "complete":
    print("NOT ALL JOBS OF THIS SESSION ARE FINISHED. The reason is written above. The next cells still run; finished jobs are safe.\\n"
          "You can choose Run all to try again. If it stops at the same place again, bring this text back.")'''

MONITOR = '''# Monitor: the state of every job of this session. To use it while the long run is going on, press the stop button of the
# cell above first (the long run itself goes on), then run this cell, then the cell above again.
code_module("launch_all").monitor(OUT)'''

LAST = '''# Copies the last new files to Drive and lists the complete and the missing jobs of ALL sessions.
# The zips to bring back are made by the notebook KBound_cifar100c_FINISH.ipynb.
stored = script("launch_all.py", "finish", *COMMON, *(["--pack"] if PACK_AT_END else []), must_work=False) == 0
if code_module("kb100_common").is_running(OUT, "launcher"):
    print("\\nThe long run is still going on. Do not close this session. Run the cell of the long run again to watch it.")
elif stored:
    drive.flush_and_unmount()                             # waits until everything is really uploaded
    print("\\nEverything of session", SESSION, "is on Google Drive now. You can close this notebook.")
    if STOP_MACHINE_AT_END and globals().get("end", {}).get("state") == "complete":
        from google.colab import runtime
        runtime.unassign()
else:
    print("\\nThe last files are perhaps not on Drive yet. The reason is written above. Do not close this session.")'''

FINISH_TITLE = """# CIFAR-100-C run, FINISH

Looks into the results of all four sessions, lists what is complete and what is missing, and packs what is complete.
**It needs no GPU:** Runtime > Change runtime type > CPU. Then Runtime > Run all, and allow the use of Google Drive.
You can run it at any time and as often as you like, also while the sessions are working. In the end, **take all zips from the same FINISH**: they belong together."""

FINISH_SETTINGS = '''# Settings. For the real run change nothing here.
DRIVE_FOLDER = "/content/drive/MyDrive/kbound_cifar100c"   # the folder in your Google Drive that holds cifar100c_code.zip
TEST_ONLY = False             # True: pack the rehearsal (folder test_only)
DOWNLOAD_ALL = False          # True: the browser also downloads the large zips (together up to about 1.8 GB)
TIME_ZONE = "America/Chicago" # only for the clock times that are shown
WORK = "/content/cifar100c_finish"   # working folder on the Colab machine'''

PACK = '''# Lists the complete and the missing jobs and makes the zips. The first time this can take some minutes: many files are copied.
PACKED = os.path.join(WORK, "packed_test" if TEST_ONLY else "packed")
script("package_results.py", "--drive", DRIVE, "--work", PACKED)'''

DOWNLOAD = '''# Offers the zips as a download and waits until all of them are really on Google Drive.
from google.colab import files
zips = sorted((n for n in os.listdir(PACKED) if n.endswith(".zip")), key=lambda n: "predictions" in n)
for name in zips if DOWNLOAD_ALL else zips[:1]:
    try:
        files.download(os.path.join(PACKED, name))
    except Exception as problem:
        print("The browser download did not start:", problem)
drive.flush_and_unmount()
print("\\nEverything is on Google Drive now. Bring back ALL of these files from the Drive folder; they belong together:")
for name in zips:
    print("  ", name)
print("You can close this notebook when the browser download has ended.")'''


def cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    return {**c, "execution_count": None, "outputs": []} if kind == "code" else c


def notebook(cells, gpu):
    meta = {"colab": {"provenance": [], **({"machine_shape": "hm", "gpuType": "G4"} if gpu else {})},
            "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"},
            **({"accelerator": "GPU"} if gpu else {})}
    return {"nbformat": 4, "nbformat_minor": 0, "metadata": meta, "cells": cells}


def notebooks():
    out = {}
    for x, role in ROLES.items():
        code = [SETTINGS.format(x=x), CONNECT, BEGIN, HARDWARE, PREPARE, GUARD, TIMING, SELFTEST, RUN, MONITOR, LAST]
        out[f"KBound_cifar100c_{x}.ipynb"] = notebook([cell("markdown", TITLE.format(x=x, role=role))] + [cell("code", c) for c in code], True)
    out["KBound_cifar100c_FINISH.ipynb"] = notebook(
        [cell("markdown", FINISH_TITLE)] + [cell("code", c) for c in (FINISH_SETTINGS, CONNECT, PACK, DOWNLOAD)], False)
    return out


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else HERE
    for name, nb in notebooks().items():
        with open(os.path.join(folder, name), "w") as f:
            json.dump(nb, f, indent=1)
            f.write("\n")
        print(name, len(nb["cells"]), "cells")
