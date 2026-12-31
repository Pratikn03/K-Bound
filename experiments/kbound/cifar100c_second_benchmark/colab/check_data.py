"""Get the image files and check them.

  python check_data.py clean --data-root DATA --out RESULTS --keep DRIVE_FOLDER/data
  python check_data.py get   --data-root DATA --out RESULTS --keep DRIVE_FOLDER/data
  python check_data.py wait  --data-root DATA --out RESULTS --keep DRIVE_FOLDER/data
  python check_data.py check --data-root DATA --out RESULTS

clean   CIFAR-100 through torchvision, which checks its MD5 (needed for the training).
get     clean, and CIFAR-100-C from its authors' Zenodo record 3555552 (2.9 GB). The two archives are kept in the
        folder --keep, so no other session has to download them. An archive that is in that folder already is used.
        The MD5 of the archive is the one on the public record page.
wait    for sessions B to D: the same from the folder --keep only; waits until session A has put the archives there.
check   shapes, labels, and the SHA-256 of every file. For CIFAR-100-C and CIFAR-100 the expected values are fixed in
        CIFAR100C_FILE_CHECKSUMS.json and in this file.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import time

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

import drive_store as D  # noqa: E402
import kb100_common as K  # noqa: E402
from kb100_common import say  # noqa: E402

ARCHIVE, FOLDER = "CIFAR-100-C.tar", "CIFAR-100-C"
URL = "https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1"
MD5, SIZE = "11f0ed0f1191edbf9fa23466ae6021d3", 2918473216
CLEAN_ARCHIVE, CLEAN_FOLDER, CLEAN_FILES = "cifar-100-python.tar.gz", "cifar-100-python", ["train", "test", "meta"]
CLEAN_SHA256 = {"train": "735e79b04f092ca3d2e6d07f368c0a7d70d48c48d28865950cc24454cf45129b",
                "test": "4b67687d9933c4db8f0831104447f15b93774f4f464bd0516f0f0f2ac83b7864",
                "meta": "a5d4786345c961390f865e93b434dbd5c6904ce880667e0cb888c97d449f28b9"}
CLEAN_MD5 = "eb9058c3a382ffc7106e4002c42a8d85"                     # the one that torchvision checks
WAIT_SECONDS = 60
TRIES, STAND_STILL = 30, ["--connect-timeout", "30", "--speed-limit", "20000", "--speed-time", "120"]
AGAIN = ("In the notebook of session A choose Runtime, Disconnect and delete runtime, then Run all. If it happens again, "
         "delete the folder \"data\" inside your Drive folder first, and then run the notebook of session A again: only "
         "session A can fill this folder.")


def type_files():
    return [t + ".npy" for t in K.TYPES] + ["labels.npy"]


def two_hashes(path):
    a, b = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            a.update(block)
            b.update(block)
    return a.hexdigest(), b.hexdigest()


def fixed_hashes():
    """Expected SHA-256 of the image files of CIFAR-100-C and CIFAR-100, as they are named in reference/data_sha256.json."""
    known = K.read_json(K.document_path("CIFAR100C_FILE_CHECKSUMS.json"))
    if not known:
        raise SystemExit("ERROR: CIFAR100C_FILE_CHECKSUMS.json is missing. Unpack the code zip again.")
    return {**{n: known["files"][n]["sha256"] for n in type_files()},
            **{f"{CLEAN_FOLDER}/{n}": h for n, h in CLEAN_SHA256.items()}}


def compare_hashes(out, now):
    """First start: write. Later: every hash must be the stored one."""
    path = os.path.join(out, "reference", "data_sha256.json")
    old = K.read_json(path) or {}
    wrong = [n for n, h in now.items() if old.get(n, h) != h]
    if wrong:
        raise SystemExit("ERROR: these image files differ from those of the first start: " + ", ".join(wrong) + ". "
                         + AGAIN)
    if set(now) - set(old):
        K.write_json(path, {**old, **now})


def unpack(archive, target, wanted):
    """Take only the wanted files out of the archive, by name."""
    os.makedirs(target, exist_ok=True)
    with tarfile.open(archive) as tar:
        for member in tar:
            name = os.path.basename(member.name)
            if member.isfile() and name in wanted:
                part = os.path.join(target, name + ".part")
                with tar.extractfile(member) as source, open(part, "wb") as f:
                    shutil.copyfileobj(source, f, 1 << 22)
                os.replace(part, os.path.join(target, name))
    missing = [n for n in wanted if not os.path.exists(os.path.join(target, n))]
    if missing:
        raise SystemExit("ERROR: the archive does not contain " + ", ".join(missing) + ". Stop and report this.")


def keep_copy(path, keep):
    """Also replaces a file of another size, for example an upload that broke off."""
    if not keep or D.has_size(keep, os.path.basename(path), os.path.getsize(path)):
        return
    for attempt in range(1, 6):
        try:
            return D.copy(path, os.path.join(keep, os.path.basename(path)))
        except OSError as e:
            if attempt == 5:
                raise SystemExit(f"ERROR: {os.path.basename(path)} could not be stored on Drive, but the other sessions need "
                                 f"it. Is Drive full? Make space, then choose Run all again. ({e})")
            K.pause(20)


def have(root, folder, names):
    return all(os.path.exists(os.path.join(root, folder, n)) for n in names)


def clean(a):
    """CIFAR-100."""
    archive = os.path.join(a.data_root, CLEAN_ARCHIVE)
    os.makedirs(a.data_root, exist_ok=True)
    if not have(a.data_root, CLEAN_FOLDER, CLEAN_FILES):
        if not os.path.exists(archive):
            from_drive(a, CLEAN_ARCHIVE)
        for attempt in range(1, 6):
            if os.path.exists(archive) and two_hashes(archive)[0] != CLEAN_MD5:
                os.remove(archive)                       # cut off or damaged: load it again
            try:
                import torchvision
                torchvision.datasets.CIFAR100(a.data_root, train=True, download=True)          # checks the MD5 itself
                break
            except Exception as e:                       # torchvision reports a broken download in several ways
                if attempt == 5:
                    raise SystemExit("ERROR: the download of CIFAR-100 did not work. Choose Run all again later. "
                                     f"({type(e).__name__}: {e})")
                say(f"{time.strftime('%H:%M:%S')} The download of CIFAR-100 broke off, trying again in a minute.")
                K.pause(60)
    if os.path.exists(archive):
        keep_copy(archive, a.keep)


def from_drive(a, name, size=None):
    """An archive that lies on Drive already is used. True if it is on this machine afterwards."""
    if not a.keep or not (D.has_size(a.keep, name, size) if size else os.path.exists(os.path.join(a.keep, name))):
        return False
    for _ in range(3):
        try:
            say(f"Taking {name} from your Drive ...")
            D.copy(os.path.join(a.keep, name), os.path.join(a.data_root, name))
            return True
        except OSError as e:
            say(f"Drive did not answer: {e}")
            K.pause(20)
    return False


def download(archive):
    """The archive of CIFAR-100-C. A connection that breaks or stands still is started again where it stopped."""
    for attempt in range(1, TRIES + 1):
        folder, name = os.path.split(archive)
        if os.path.exists(archive) and os.path.getsize(archive) > SIZE:
            os.remove(archive)
        if not D.has_size(folder, name, SIZE):
            subprocess.run(["curl", "-L", "--fail", *STAND_STILL, "-C", "-", "-sS", "-o", archive, URL])
        if D.has_size(folder, name, SIZE):
            return
        size = os.path.getsize(archive) if os.path.exists(archive) else 0
        say(f"{time.strftime('%H:%M:%S')} The download stopped at {size / 1e9:.2f} of {SIZE / 1e9:.2f} GB "
            f"(attempt {attempt} of {TRIES}).")
        K.pause(30)
    raise SystemExit("ERROR: the download of CIFAR-100-C did not work. Choose Run all again later; it goes on where it stopped.")


def take_corrupted(a, archive):
    """Check the archive of CIFAR-100-C, keep a copy on Drive and unpack it."""
    md5, sha = two_hashes(archive)
    if md5 != MD5 or os.path.getsize(archive) != SIZE:
        os.remove(archive)
        raise SystemExit("ERROR: the archive of CIFAR-100-C is not the published one (wrong MD5). " + AGAIN)
    compare_hashes(a.out, {ARCHIVE: sha})
    keep_copy(archive, a.keep)
    unpack(archive, os.path.join(a.data_root, FOLDER), type_files())
    os.remove(archive)


def get(a):
    clean(a)
    archive = os.path.join(a.data_root, ARCHIVE)
    if not have(a.data_root, FOLDER, type_files()):
        here = D.has_size(a.data_root, ARCHIVE, SIZE)
        if not here and from_drive(a, ARCHIVE, SIZE):
            here = two_hashes(archive)[0] == MD5
            if not here:
                say("The copy on Drive is damaged; it is replaced.")
                os.remove(archive)
                os.remove(os.path.join(a.keep, ARCHIVE))
        if not here:
            say("Downloading CIFAR-100-C (2.9 GB). This can take from a few minutes to more than an hour ...")
            download(archive)
        take_corrupted(a, archive)
    say("All image files are here.")


def wait(a):
    """Sessions B to D never write into the shared folder: they take the archives as soon as session A has stored them."""
    start = time.time()
    while not have(a.data_root, CLEAN_FOLDER, CLEAN_FILES) or not have(a.data_root, FOLDER, type_files()):
        try:
            os.makedirs(a.data_root, exist_ok=True)
            D.look_again(a.keep)
            if not have(a.data_root, CLEAN_FOLDER, CLEAN_FILES) and os.path.exists(os.path.join(a.keep, CLEAN_ARCHIVE)):
                archive = os.path.join(a.data_root, CLEAN_ARCHIVE)
                D.copy(os.path.join(a.keep, CLEAN_ARCHIVE), archive)
                if two_hashes(archive)[0] == CLEAN_MD5:
                    unpack(archive, os.path.join(a.data_root, CLEAN_FOLDER), CLEAN_FILES)
                os.remove(archive)
            if not have(a.data_root, FOLDER, type_files()) and D.has_size(a.keep, ARCHIVE, SIZE):
                archive = os.path.join(a.data_root, ARCHIVE)
                D.copy(os.path.join(a.keep, ARCHIVE), archive)
                take_corrupted(argparse.Namespace(**{**vars(a), "keep": None}), archive)
        except OSError as e:
            say(f"{time.strftime('%H:%M:%S')} Drive did not answer, trying again: {e}")
        if not have(a.data_root, CLEAN_FOLDER, CLEAN_FILES) or not have(a.data_root, FOLDER, type_files()):
            say(f"{time.strftime('%H:%M:%S')} Waiting for session A: the images are not on Drive yet."
                + D.life_of_session_a(os.path.dirname(os.path.abspath(a.keep)))
                + (" If session A is not running, open its notebook and choose Run all." if time.time() - start > 1800 else ""))
            time.sleep(WAIT_SECONDS)
    say("All image files are here.")


def check_corrupted(folder, y_test, names):
    """Shape of every type file; the five blocks of labels.npy equal the test labels in order."""
    for n in names:
        x = np.load(os.path.join(folder, n), mmap_mode="r")
        if x.shape != (50000, 32, 32, 3) or x.dtype != np.uint8:
            raise SystemExit(f"ERROR: {n} has the shape {x.shape} and not 50000 x 32 x 32 x 3. " + AGAIN)
    y = np.load(os.path.join(folder, "labels.npy")).astype(int)
    if y.shape != (50000,) or any(not np.array_equal(y[i:i + K.SET_SIZE], y_test) for i in range(0, 50000, K.SET_SIZE)):
        raise SystemExit("ERROR: the labels of the corrupted images are not the test labels in order. Stop and report this.")


def check(a):
    import run_core as C
    st, G = K.Settings(a.out), C.load_generator()
    if st.benchmark == "invented100":
        say("Invented images: nothing to check.")
        return
    hundred = st.which == "100"
    folder = os.path.join(a.data_root, FOLDER if hundred else "CIFAR-10-C")
    clean_folder = os.path.join(a.data_root, CLEAN_FOLDER if hundred else "cifar-10-batches-py")
    clean_files = CLEAN_FILES if hundred else ["test_batch", "batches.meta"] + [f"data_batch_{i}" for i in range(1, 6)]
    _, y_test = C.load_clean(G, st, a.data_root)
    _, y_train = C.load_clean(G, st, a.data_root, train=True)
    for y, per in ((y_test, 10000 // st.classes), (y_train, 50000 // st.classes)):
        if not np.array_equal(np.bincount(y, minlength=st.classes), np.full(st.classes, per)):
            raise SystemExit("ERROR: the clean images do not have equal numbers per class. Stop and report this.")
    check_corrupted(folder, y_test, type_files()[:-1])
    paths = {n: os.path.join(folder, n) for n in type_files()}
    paths.update({f"{os.path.basename(clean_folder)}/{n}": os.path.join(clean_folder, n) for n in clean_files})
    now = {n: K.sha256(p) for n, p in paths.items()}
    if hundred:
        wrong = [n for n, h in fixed_hashes().items() if now[n] != h]
        if wrong:
            raise SystemExit("ERROR: these image files are not the published ones: " + ", ".join(wrong) + ". " + AGAIN)
    compare_hashes(a.out, now)
    say(f"All {len(paths)} image files are right: shapes, labels, and the expected SHA-256.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["clean", "get", "wait", "check"])
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--keep", help="shared folder data/ on Drive with the two archives")
    a = p.parse_args()
    {"clean": clean, "get": get, "wait": wait, "check": check}[a.what](a)


if __name__ == "__main__":
    main()
