"""Section 5 of PLAN.md: run s7, s10 and s12, unchanged, with the new panel in place of the saved one.

  python3.11 run_analysis.py --panel NEW_PANEL_FOLDER --tree EMPTY_WORK_FOLDER --out RESULT_FOLDER [--workers N]

The scripts write into their own results folder and find the panel at a fixed path. So the needed part of the repository is
copied to --tree, the panel is replaced there, and the scripts run there. The repository is only read.
Stops if a script is not the one named in scripts.json, or if the library versions differ from those of the stored results.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
KB, DOC = "experiments/kbound", "docs/research/kbound"
R5 = f"{KB}/revision_r5_paper_support"
PANEL = f"{KB}/results/win_hunt_v5/cifar10c_aggr"
COPY = ["kga", f"{KB}/revision_r1", f"{KB}/revision_r4_rule_comparison", R5, f"{KB}/poem_aetta", f"{KB}/results/reconciled_panels_v1",
        f"{KB}/results/cifar101_multiseed_v1", f"{KB}/results/mixed_headtohead_v1", f"{KB}/results/win_hunt_v5", f"{DOC}/next_phase", f"{DOC}/scripts/pacs_vlcs_runner.py",
        f"{DOC}/archive/superseded_empirical_authorities_2026-09-02/tree/research_lock/WIN_HUNT_v5_PROTOCOL_SHELL.yaml"]
RESULTS = ["s7_unseen_type_designs", "s10_few_cluster_intervals", "s12_interval_value_by_type"]
VERSIONS = {"python": "3.11.14", "numpy": "2.3.5", "scipy": "1.17.1", "scikit_learn": "1.9.0"}      # those of the stored s7, s10 and s12
# s10 has no option for the number of processes; it is a constant of s8 and does not change any number.
S10 = "import sys; sys.path.insert(0, sys.argv.pop(1)); import s8_other_panels_and_corrections as s8; s8.WORKERS = int(sys.argv.pop(1)); import s10_few_cluster_intervals as s; s.main()"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--panel", required=True)
    p.add_argument("--tree", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    import platform
    import numpy
    import scipy
    import sklearn
    here = dict(python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__, scikit_learn=sklearn.__version__)
    if here != VERSIONS:
        sys.exit(f"ERROR: versions {here}; the stored results were made with {VERSIONS}.")
    tree, out, panel = Path(a.tree).resolve(), Path(a.out).resolve(), Path(a.panel).resolve()
    if tree.exists() and any(tree.iterdir()):
        sys.exit("ERROR: the work folder is not empty.")
    scripts = json.loads((HERE / "scripts.json").read_text())
    changed = [f for f, h in scripts.items() if sha256(REPO / f) != h]
    if changed:
        sys.exit("ERROR: these scripts are not the ones named in the plan: " + ", ".join(changed))
    for rel in COPY:
        (tree / rel).parent.mkdir(parents=True, exist_ok=True)
        if (REPO / rel).is_dir():
            shutil.copytree(REPO / rel, tree / rel, ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))
        else:
            shutil.copyfile(REPO / rel, tree / rel)
    for d in (REPO / KB / "results").glob("win_hunt_v5_*"):      # s7 lists the names of these folders, nothing else
        if d.is_dir():
            (tree / KB / "results" / d.name).mkdir()
    shutil.rmtree(tree / PANEL)
    shutil.copytree(panel, tree / PANEL)
    stored = json.loads((tree / R5 / "results/s7_unseen_type_designs.json").read_text())["panels"]
    refit = json.loads((tree / R5 / "results/s10_few_cluster_intervals.json").read_text())["s8_parts_ABC_in_other_environment"]
    (tree / "s10_refit.json").write_text(json.dumps(refit))      # the scikit-learn 1.8.0 rows of S65; they do not use this grid
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    n, r5 = str(a.workers), tree / R5
    for cmd in ([r5 / "s7_unseen_type_designs.py", "--workers", n],
                ["-c", S10, r5, n, *(["--attach-refit", tree / "s10_refit.json"] if refit else [])],
                [r5 / "s12_interval_value_by_type.py", "--workers", n]):
        subprocess.run([sys.executable, *map(str, cmd)], check=True, cwd=tree, env=env)
    out.mkdir(parents=True, exist_ok=True)
    for name in RESULTS:
        shutil.copyfile(r5 / "results" / f"{name}.json", out / f"{name}.json")
    new = json.loads((out / "s7_unseen_type_designs.json").read_text())["panels"]
    same = {k: new[k] == stored[k] for k in stored if k.startswith("P1/")}
    (out / "run_analysis.json").write_text(json.dumps(dict(
        environment=here, scripts=scripts, run_analysis=sha256(__file__), panel_files={f.relative_to(panel).as_posix(): sha256(f) for f in sorted(panel.rglob("*.json"))},
        six_type_panels_equal_to_the_stored_s7=same, results={n: sha256(out / f"{n}.json") for n in RESULTS}), indent=1) + "\n")
    print("Six-type panels (not touched by this run) equal to the stored result:", same)


if __name__ == "__main__":
    main()
