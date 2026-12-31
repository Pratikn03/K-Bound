"""Check the five notebooks without Colab:  python run_notebooks.py --work EMPTY_FOLDER [--letters A B]

1. Every notebook is valid nbformat 4 JSON without stored outputs, every code cell compiles, and A to D differ only in the letter.
2. The code cells of the notebooks are run from top to bottom as plain programs, at the same time for all letters: invented images, a very
   small network, the processor. A folder takes the place of Google Drive, and a stand-in takes the place of the module google.colab.
3. Notebook A once more ("Run all" again), then FINISH.
Only the settings are replaced: folder names, DEVICE, BENCHMARK, TEST_SETTINGS, TEST_ONLY. Not tested by this: Colab itself, Google Drive,
the GPU, the downloads, a lost connection, and the picture of the monitor in the browser.
"""
import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
COLAB = os.path.join(os.path.dirname(HERE), "colab")
LETTERS = ["A", "B", "C", "D"]
STAND_IN = '''import os
class _Drive:
    def mount(self, folder, force_remount=False): print("[stand-in] drive.mount", folder, force_remount)
    def flush_and_unmount(self): print("[stand-in] drive.flush_and_unmount")
class _Files:
    def download(self, path): print("[stand-in] files.download", os.path.basename(path), os.path.getsize(path) > 0)
class _Runtime:
    def unassign(self): print("[stand-in] runtime.unassign")
drive, files, runtime = _Drive(), _Files(), _Runtime()
'''
TEST = {"tiny_net": True, "blocks": ["gaussian_noise_s1", "fog_s5"], "conditions": [0, 8, 20], "seeds": [0, 1], "aetta_passes": 2,
        "training": {"epochs": 20, "checkpoint_every": 1, "training_images": 6000}, "long_images": 240, "long_streams": ["fog_s5", "clean_s0"]}


def load(name):
    with open(os.path.join(COLAB, name)) as f:
        nb = json.load(f)
    assert nb["nbformat"] == 4 and nb["cells"][0]["cell_type"] == "markdown", name
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert all(c["outputs"] == [] and c["execution_count"] is None for c in nb["cells"] if c["cell_type"] == "code"), name
    for i, c in enumerate(cells):
        lines = [re.sub(r"^(\s*)[!%].*", r"\1pass", x) for x in c.splitlines()]
        compile("\n".join(lines), f"{name}, code cell {i + 1}", "exec")
    print(f"{name}: {len(cells)} code cells compile, no outputs stored")
    return cells


def replaced(cells, drive, work):
    s, new = cells[0], {"DRIVE_FOLDER": repr(drive), "WORK": repr(work), "TEST_ONLY": "True", "DEVICE": '"cpu"', "BENCHMARK": '"invented100"'}
    for k, v in new.items():
        s = re.sub(rf"(?m)^{k} = .*$", lambda m: f"{k} = {v}", s)
    s = re.sub(r"(?ms)^TEST_SETTINGS = .*", lambda m: f"TEST_SETTINGS = {TEST!r}", s)
    return ["def display(*a): pass\n" + s, *cells[1:]]


def start(name, cells, drive, work, log):
    path = os.path.join(work, name + ".py")
    os.makedirs(work, exist_ok=True)
    with open(path, "w") as f:
        f.write("\n\n".join(f"print('--- code cell {i + 1}', flush=True)\n{c}" for i, c in enumerate(replaced(cells, drive, work))))
    env = dict(os.environ, PYTHONPATH=os.path.join(os.path.dirname(drive), "stand_in"), KB_WAIT_SECONDS="3", KB_PAUSE="0.05", PYTHONDONTWRITEBYTECODE="1")
    return subprocess.Popen(["nice", "-n", "10", sys.executable, "-u", "-B", path], stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env, cwd=work)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True)
    p.add_argument("--letters", nargs="+", default=LETTERS)
    a = p.parse_args()
    nb = {x: load(f"KBound_cifar100c_{x}.ipynb") for x in LETTERS}
    finish = load("KBound_cifar100c_FINISH.ipynb")
    first = lambda x: nb[x][0].replace(f'SESSION = "{x}"', "SESSION")  # noqa: E731
    assert all(first(x) == first("A") and nb[x][1:] == nb["A"][1:] for x in LETTERS)
    print("A to D differ only in the letter and the title")
    drive = os.path.join(a.work, "drive")
    os.makedirs(drive)
    os.makedirs(os.path.join(a.work, "stand_in", "google"))
    with open(os.path.join(a.work, "stand_in", "google", "colab.py"), "w") as f:
        f.write(STAND_IN)
    subprocess.run([sys.executable, "-B", os.path.join(COLAB, "build_code.py"), "--zip", os.path.join(drive, "cifar100c_code.zip")], check=True)
    out = lambda x: os.path.join(a.work, x + ".txt")  # noqa: E731
    runs = {x: start(x, nb[x], drive, os.path.join(a.work, "machine_" + x), out(x)) for x in a.letters}
    for x, q in runs.items():
        print(f"notebook {x}: exit code {q.wait()}", flush=True)
    print("notebook A, Run all again: exit code", start("A2", nb["A"], drive, os.path.join(a.work, "machine_A"), out("A_again")).wait())
    print("FINISH: exit code", start("FINISH", finish, drive, os.path.join(a.work, "machine_F"), out("FINISH")).wait())
    print(open(out("FINISH")).read())


if __name__ == "__main__":
    main()
