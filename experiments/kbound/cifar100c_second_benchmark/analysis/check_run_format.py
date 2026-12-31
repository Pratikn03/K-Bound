#!/usr/bin/env python3
"""Is a small set of zips of the run code readable for the analysis? For tests before the run. Nothing is analysed and no score is shown.

    python3.11 analysis/check_run_format.py --results kbound_cifar100c_results.zip --predictions kbound_cifar100c_predictions_*.zip

It takes zips made with test settings (some blocks, conditions and stream seeds, any device) and makes the checks of c100_data.py on every
complete job. What a test cannot fulfil is counted and not called a fault: the device, the benchmark, the training recipe, the accuracy.
"""
from __future__ import annotations

import argparse
import collections
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c100_base as B  # noqa: E402
import c100_data as D  # noqa: E402

EXPECTED = ("not computed on an NVIDIA GPU", "marked as invented", "wrong benchmark, model or stream seed", "manifest.json: benchmark is", "manifest.json: test_settings is", "aetta_passes is neither",
            "the training log does not hold 100 epochs", "accuracy on the held-out training images is below", "reference/data_sha256.json does not name", "self_test.json does not show", "check 7", "check 4b",
            "is not the planned split", "the last checkpoint is not the source model")


def use_test_settings(test):
    """The names of a small run in place of those of the real one. Returns the old ones."""
    old = {k: getattr(D, k) for k in ("SETTINGS", "BLOCK_NAMES", "GRID_JOBS", "SEEDS", "LONG", "LONG_IMAGES")}
    seeds = [s for s in B.SEEDS if test.get("seeds") is None or s in test["seeds"]]
    D.SETTINGS = [B.SETTINGS[i] for i in test.get("conditions") or range(len(B.SETTINGS))]
    D.BLOCK_NAMES = list(test.get("blocks") or B.BLOCK_NAMES)
    D.GRID_JOBS = {p: [j for j in v if j[1] in seeds] for p, v in D.GRID_JOBS.items()}
    D.SEEDS = tuple(seeds)
    if test.get("long_streams"):
        D.LONG = [(b.rsplit("_s", 1)[0], int(b.rsplit("_s", 1)[1])) for b in test["long_streams"]]
    D.LONG_IMAGES = test.get("long_images") or D.LONG_IMAGES
    return old


def check(results, predictions):
    """Returns (faults, number of differences that a test cannot avoid, what was checked)."""
    R, P = D.Store(results).verify(), {}
    for p in predictions:
        s = D.Store(p).verify()
        P[s.manifest["model"]] = s
    old = use_test_settings(R.manifest["settings"]["test"])
    try:
        bad, seen = [], collections.Counter()
        states, ready = D.part_states(R)
        claimed = R.manifest.get("status", {})
        bad += [f"{p}: MANIFEST.json says {claimed.get(p)}, the lists of finished units say {states[p]}" for p in D.PARTS if (claimed.get(p) == "COMPLETE") != (states[p] == "COMPLETE")]
        faults, _, _, y, y_held = D.source_checks(R, list(P), invented=True)
        bad += faults + D.logit_check(R, list(P))
        sums = {"generator": D.GENERATOR_SHA256, "pub_scores": D.PUB_SHA256, **{n: D.hashlib.sha256(R.read(n)).hexdigest() for n in ("PLAN.md", "METHODS.md")}}
        jobs = {(m, s): p for p in D.GRID_JOBS for m, s in ready[p] if m in P}
        for (m, s), p in jobs.items():
            cells, est, mor, faults, info = D.read_job(R, m, s, False, sums)
            bad += faults
            if not cells:
                continue
            rows = {}
            for r in cells:
                rows.setdefault("{}_{}".format(*r["condition"].split("|")[:2]), {})[r["condition"], r["method"]] = (r["k0"], r["ka"], r["draw_sha"])
            for b in D.BLOCK_NAMES:
                name = f"outputs/{m}/seed{s}/{b}.npz"
                if name not in P[m].names or P[m].files[name]["sha256"] != (info["outputs"][b] or {}).get("sha256"):
                    bad.append(f"{name} is missing or not the file named in blocks.jsonl")
                else:
                    bad += D.job_check_block(str(P[m].path), m, s, b, rows[b], y)[0]
                    seen["grid blocks"] += 1
            for session in info["sessions"]:
                if not R.find(re.escape(f"gradient_guard_{m}_{session}.json")):
                    bad.append(f"{m}, session {session}: no gradient check")
        lines = {(x["part"], x["model"], x["stream_seed"], x["unit"]): x for x in R.lines("extras/extras_done.jsonl")}
        listed = {k: x["files"] for k, x in lines.items()}
        bad += [f"{', '.join(map(str, k))}: the hashes of the code are missing" for k, x in lines.items() if set(x.get("code") or {}) != set(D.EXTRA_CODE)]
        passed = {m: [g["session"] for g in (R.json(n) for n in R.find(rf"gradient_guard_{m}_.*\.json")) if g.get("passed") is True] for m in P}
        for p in D.PARTS[1:]:
            for u in [] if p in D.GRID_JOBS else [u for u in D.planned_units(p) if u[:2] in ready[p] and u[0] in P]:
                lost = [n for n, f in listed[(p, *u)].items() for st in [R if n.endswith(".jsonl") else P[u[0]]] if n not in st.names or st.files[n]["sha256"] != f["sha256"]]
                if lost:
                    bad.append(f"{p}: {lost[0]} is missing or not the file named in extras_done.jsonl")
                elif p in D.SMALL_PARTS and p != "R6" or u[:2] in jobs:
                    bad += D.job_check_unit(str(P[u[0]].path), str(R.path), p, *u, y, y_held, passed[u[0]], False)[0]
                    seen[f"{p} units"] += 1
    finally:
        for k, v in old.items():
            setattr(D, k, v)
    faults = [x for x in bad if not any(e in x for e in EXPECTED)]
    return faults, len(bad) - len(faults), dict(seen)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", required=True)
    p.add_argument("--predictions", nargs="*", default=[])
    a = p.parse_args()
    faults, expected, seen = check(a.results, a.predictions)
    print("Checked:", ", ".join(f"{v} {k}" for k, v in seen.items()) or "no complete job")
    print(f"{expected} differences that a test cannot avoid (device, benchmark, training recipe) were left aside.")
    if faults:
        sys.exit(f"{len(faults)} FAULT(S):\n  " + "\n  ".join(faults[:30]))
    print("The format is the one that the analysis reads.")


if __name__ == "__main__":
    main()
